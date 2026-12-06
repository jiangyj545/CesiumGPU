/**
 * entityGroundDepthBias.spec.ts – 引擎契约：地表图元深度偏置「谁来开」。
 * （偏置量 / 着色器 / Primitive 开关本身见 groundDepthBias.spec.ts）
 *
 * 背景（2026-11-26）：影像层不再无条件下沉 300 m 之后，贴着地表画的内容与影像壳
 * 处在同一层，深度测试分不出先后。EntityVisualizer 给「贴着地表」的 polygon /
 * polyline / path 图元开 Primitive.groundDepthBias；Model 给「原点在地表附近」的
 * 模型的全部子图元开。本 spec 钉死：
 *   ① 折线：真椭球高度 0 的输入 → 1；10 km 高空 → 0；单位球输入（中纬度大地高
 *      约 +5.4 km，本来就浮在影像上方）→ 0；
 *   ② 多边形：非贴地多边形的输出顶点一律在半径 1 + height 的球面上——30°N 大地高
 *      约 +5.4 km → 0（与输入点半径无关）；约 2°N 约 +26 m → 1；polygon.height 抬过
 *      上限 → 0；
 *   ③ 贴地模式（heightReference: 'clampToGround'）：给出了采样器 → 1（哪怕顶点贴在
 *      1500 m 的地形上）；没有可用采样器 → 按输出顶点判；
 *   ④ 轨迹：空中 → 0，贴地 → 1；
 *   ⑤ 不经判定的图元：柱体 → 0；
 *   ⑥ 模型（真 Model.fromGltfAsync + 最小 GLB）：原点高度 0 → 全部子图元（含半透明）
 *      → 1；10 km 高空 → 0；applyModelMatrix() 抬到空中 → 变 0，每个子图元恰多写一次
 *      UBO，原样重复调用不写；经 EntityVisualizer 的实体模型同样生效。
 *
 * 断言对象是「仍在场的图元」的模型 UBO 槽 data[39]（= shader 里的
 * model.originLo.w）：Context 用记录型桩，writeBuffer 按目标 buffer 记下数据快照与
 * 写入次数（录制思路同 entityClampToGround.spec）。「贴着地表」的大地高前提用
 * geodeticHeightMetres 读回顶点核对，不靠「实现一定这样」。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import { Model, type ModelSceneHost } from '../../src/scene/Model';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity } from '../../src/dataSource/Entity';
import { CallbackProperty } from '../../src/dataSource/CallbackProperty';
import { Context } from '../../src/renderer/Context';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import { Matrix4 } from '../../src/math/Matrix4';
import { Transforms } from '../../src/math/Transforms';
import { GROUND_HEIGHT_LIMIT_METRES, geodeticHeightMetres } from '../../src/scene/groundDepthBias';
import { GeometryPipeline } from '../../src/geometry/GeometryPipeline';
import { buildGlb } from '../loader/helpers';

const EARTH = 6378137.0;
/** 顶点缓冲步长：[px, py, pz, nx, ny, nz, u, v]。 */
const VERTEX_STRIDE = GeometryPipeline.VERTEX_STRIDE;
/** 首帧与第二帧时刻：轨迹要两个采样点才建图元。 */
const T0 = 0.1;
const T1 = 0.2;

// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，stub 即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

/** 本文件创建的 blob URL（真 Model 加载用），用例结束统一 revoke。 */
const blobUrls: string[] = [];

afterEach(() => {
  for (const url of blobUrls) URL.revokeObjectURL(url);
  blobUrls.length = 0;
  vi.restoreAllMocks(); // Model.fromGltfAsync 的 spy 不跨用例
});

// ── 夹具 ─────────────────────────────────────────────────────────────────────

const d2r = (deg: number): number => (deg * Math.PI) / 180;

/** 单位球近似（地心纬度，模长恒 1）。 */
const onSphere = (lonDeg: number, latDeg: number): Cartesian3 =>
  new Cartesian3(
    Math.cos(d2r(latDeg)) * Math.cos(d2r(lonDeg)),
    Math.cos(d2r(latDeg)) * Math.sin(d2r(lonDeg)),
    Math.sin(d2r(latDeg)),
  );

/** 真椭球面上的点（归一化 ECEF）：大地高 = heightM。 */
const onEllipsoid = (lonDeg: number, latDeg: number, heightM = 0): Cartesian3 =>
  Cartesian3.fromDegreesNormalized(lonDeg, latDeg, heightM);

/** 以 (lon, lat) 为中心、半边长 dDeg（度）的 4 角环：[左下, 右下, 右上, 左上]。 */
function squareRing(
  lon: number,
  lat: number,
  dDeg: number,
  at: (lonDeg: number, latDeg: number) => Cartesian3 = onSphere,
): Cartesian3[] {
  return [at(lon - dDeg, lat - dDeg), at(lon + dDeg, lat - dDeg), at(lon + dDeg, lat + dDeg), at(lon - dDeg, lat + dDeg)];
}

/**
 * 三个点的折线（每段约 20–30 km）。低于 50 公里的缺省上限；heightM = 0 时是真椭球
 * 高度 0 的点，两端都贴地，缺省还会按 5 公里的近地规则沿弧加密（2026-11-27 起）——
 * 本文件只读顶点的大地高、不断言顶点数，加密出的中间点同样贴着椭球面。
 */
const line = (heightM: number): Cartesian3[] => [
  onEllipsoid(110, 30, heightM),
  onEllipsoid(110.2, 30.2, heightM),
  onEllipsoid(110.4, 30, heightM),
];

// ── 记录型桩 ─────────────────────────────────────────────────────────────────

interface RecordedWrite {
  data: Float32Array | Uint32Array;
  /** 该 buffer 累计被 writeBuffer 的次数。 */
  count: number;
}
type Writes = Map<object, RecordedWrite>;

/** 记录型桩 Context：writeBuffer 按目标 buffer 记下数据快照与写入次数。 */
function stubContext(): { context: Context; writes: Writes } {
  const writes: Writes = new Map();
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', destroy: () => undefined }),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    queue: { writeTexture: () => undefined },
  };
  const context = {
    device,
    drawingBufferHeight: 800,
    writeBuffer: (buffer: object, _offset: number, data: Float32Array | Uint32Array) => {
      const previous = writes.get(buffer);
      writes.set(buffer, { data: data.slice(), count: (previous?.count ?? 0) + 1 });
    },
    createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
  return { context, writes };
}

interface Harness {
  visualizer: EntityVisualizer;
  added: Primitive[];
  /** 仍在场景中的图元（已 remove 的不计），保持入场顺序。 */
  live: () => Primitive[];
  writes: Writes;
}

/** 记录型 host：add* 入 added、primitives.remove 入 removed；`_context` 供真 Model 加载取用。 */
function makeVisualizer(collection: EntityCollection, hostSample?: (lon: number, lat: number) => number): Harness {
  const { context, writes } = stubContext();
  const added: Primitive[] = [];
  const removed: Primitive[] = [];
  const host: EntityVisualizerHost & { _context: Context } = {
    primitives: {
      remove: (p: Primitive) => {
        removed.push(p);
      },
    } as unknown as PrimitiveCollection,
    addPrimitive: (p) => added.push(p),
    addTransparentPrimitive: (p) => added.push(p),
    camera: { position: new Cartesian3(2, 0, 0), frustum: { fov: 1 } },
    viewportHeightPx: 800,
    // 真 Model.fromGltfAsync 经 scene._context 取 Context（Scene 同款）。
    _context: context,
    ...(hostSample ? { sampleTerrainHeight: hostSample } : {}),
  };
  const visualizer = new EntityVisualizer(context, collection, host);
  const live = (): Primitive[] => added.filter((p) => !removed.includes(p));
  return { visualizer, added, live, writes };
}

/** 建集合 + 可视化器并挂上实体（构造即建几何：live() 此刻已有图元）。 */
function setup(entities: Entity[], hostSample?: (lon: number, lat: number) => number): Harness {
  const collection = new EntityCollection();
  for (const entity of entities) collection.add(entity);
  return makeVisualizer(collection, hostSample);
}

// ── 读回工具 ─────────────────────────────────────────────────────────────────

/** 图元某个 buffer（私有字段 `_modelUniformBuffer` / `_vertexBuffer` …）的写入记录。 */
function written(writes: Writes, primitive: Primitive, field: string): RecordedWrite {
  const buffer = (primitive as unknown as Record<string, object>)[field];
  const write = writes.get(buffer);
  if (!write) throw new Error(`图元的 ${field} 数据未下发（桩 Context 没记到 writeBuffer）`);
  return write;
}

/** 模型 UBO 槽 data[39]（= shader 里的 model.originLo.w）：1 = 地表深度偏置开。 */
function biasFlag(writes: Writes, primitive: Primitive): number {
  return (written(writes, primitive, '_modelUniformBuffer').data as Float32Array)[39];
}

/** 图元的顶点位置（按顶点缓冲顺序）。 */
function vertexPositions(primitive: Primitive, writes: Writes): Cartesian3[] {
  const v = written(writes, primitive, '_vertexBuffer').data as Float32Array;
  const positions: Cartesian3[] = [];
  for (let o = 0; o + 2 < v.length; o += VERTEX_STRIDE) {
    positions.push(new Cartesian3(v[o], v[o + 1], v[o + 2]));
  }
  return positions;
}

const heightOf = (p: Cartesian3): number => geodeticHeightMetres(p.x, p.y, p.z);

/** 场上图元里的多边形（opaque 路由）；polyline 恒 translucent，借此区分。 */
function polygonOf(primitives: Primitive[]): Primitive {
  const found = primitives.find((p) => !p.translucent);
  expect(found, '场上应有 opaque 多边形').toBeDefined();
  if (!found) throw new Error('场上应有 opaque 多边形');
  return found;
}

/** 场上图元里的折线（恒 translucent）。 */
function polylineOf(primitives: Primitive[]): Primitive {
  const found = primitives.find((p) => p.translucent);
  expect(found, '场上应有 translucent 折线').toBeDefined();
  if (!found) throw new Error('场上应有 translucent 折线');
  return found;
}

/** 白盒读取实体的图元条目：轨迹 / 柱体 / 模型不都进 `added` 之外的列表，按实体取。 */
interface EntityEntry {
  pathPrimitive: Primitive | null;
  cylinderPrimitive: Primitive | null;
  model: Model | null;
}
function entryOf(visualizer: EntityVisualizer, entity: Entity): EntityEntry {
  const entry = (visualizer as unknown as { _visuals: Map<Entity, EntityEntry> })._visuals.get(entity);
  expect(entry, '实体应被可视化器跟踪').toBeDefined();
  if (!entry) throw new Error('实体应被可视化器跟踪');
  return entry;
}

// ── ① 折线 ──────────────────────────────────────────────────────────────────

describe('① 折线：按输出顶点的大地高判定', () => {
  it('高度 0 的折线（输入在真椭球面）→ 1', () => {
    const { live, writes } = setup([new Entity({ polyline: { positions: line(0) } })]);
    const prim = polylineOf(live());
    // 前提：折线保留输入半径，输出顶点都贴着椭球面
    const positions = vertexPositions(prim, writes);
    expect(positions.length).toBeGreaterThan(0);
    for (const p of positions) expect(Math.abs(heightOf(p)), '高度 0 折线的输出顶点').toBeLessThan(1);
    expect(biasFlag(writes, prim)).toBe(1);
  });

  it('顶点在 10 km 高空的折线 → 0', () => {
    const { live, writes } = setup([new Entity({ polyline: { positions: line(10_000) } })]);
    const prim = polylineOf(live());
    for (const p of vertexPositions(prim, writes)) expect(heightOf(p), '10 km 折线的输出顶点').toBeGreaterThan(9999);
    expect(biasFlag(writes, prim)).toBe(0);
  });

  it('单位球输入的折线（30°N 大地高约 +5.4 km，浮在影像上方）→ 0', () => {
    const positions = [onSphere(110, 30), onSphere(110.2, 30.2), onSphere(110.4, 30)];
    const { live, writes } = setup([new Entity({ polyline: { positions } })]);
    const prim = polylineOf(live());
    for (const p of vertexPositions(prim, writes)) expect(heightOf(p), '单位球折线的输出顶点').toBeGreaterThan(5000);
    expect(biasFlag(writes, prim)).toBe(0);
  });
});

// ── ② 多边形 ────────────────────────────────────────────────────────────────

describe('② 多边形：非贴地多边形的输出顶点在半径 1 + height 的球面上', () => {
  it('30°N 上建的多边形（输出顶点大地高约 +5.4 km）→ 0；输入在真椭球面上也一样', () => {
    const { live, writes } = setup([
      new Entity({ polygon: { hierarchy: { positions: squareRing(110, 30, 0.1) } } }),
      new Entity({ polygon: { hierarchy: { positions: squareRing(112, 30, 0.1, onEllipsoid) } } }),
    ]);
    const [fromSphere, fromEllipsoid] = live();
    if (!fromSphere || !fromEllipsoid) throw new Error('场上应有两个多边形');
    for (const prim of [fromSphere, fromEllipsoid]) expect(prim.translucent, '多边形走 opaque 路由').toBe(false);
    for (const [tag, prim] of [['单位球输入', fromSphere], ['椭球面输入', fromEllipsoid]] as const) {
      const positions = vertexPositions(prim, writes);
      expect(positions).toHaveLength(4);
      // 前提：输出顶点都被放回单位球面（半径 1 + height），与输入半径无关
      for (const p of positions) {
        expect(Math.abs(Cartesian3.magnitude(p) - 1), `${tag}：输出顶点半径`).toBeLessThan(1e-6);
        expect(heightOf(p), `${tag}：输出顶点大地高`).toBeGreaterThan(5000);
        expect(heightOf(p), `${tag}：输出顶点大地高`).toBeLessThan(6000);
      }
      expect(biasFlag(writes, prim), tag).toBe(0);
    }
  });

  it('约 2°N 的多边形（输出顶点大地高约 +26 m，落在判定上限内）→ 1', () => {
    const { live, writes } = setup([new Entity({ polygon: { hierarchy: { positions: squareRing(110, 2, 0.1) } } })]);
    const prim = polygonOf(live());
    for (const p of vertexPositions(prim, writes)) {
      expect(heightOf(p), '2°N 多边形的输出顶点大地高').toBeGreaterThan(20);
      expect(heightOf(p), '2°N 多边形的输出顶点大地高').toBeLessThan(40);
    }
    expect(biasFlag(writes, prim)).toBe(1);
  });

  it('polygon.height 把面抬过判定上限 → 0（上限内 → 1）', () => {
    const at = (height: number): Entity =>
      new Entity({ polygon: { hierarchy: { positions: squareRing(110, 2, 0.1) }, height } });
    const { live, writes } = setup([
      at((GROUND_HEIGHT_LIMIT_METRES - 60) / EARTH), // 26 + 40 ≈ 66 m
      at((GROUND_HEIGHT_LIMIT_METRES + 60) / EARTH), // 26 + 160 ≈ 186 m
    ]);
    const [low, high] = live();
    if (!low || !high) throw new Error('场上应有两个多边形');
    expect(biasFlag(writes, low)).toBe(1);
    expect(biasFlag(writes, high)).toBe(0);
  });
});

// ── ②b perPositionHeight（Cesium 同名语义，2026-12-06）────────────────────

describe('②b polygon.perPositionHeight：逐顶点保留输入半径，贴着地表时判地表 → 1', () => {
  // 背景（2026-12-05 第四轮独立检查，119 页）：顶点在真椭球面上的非贴地多边形被放回
  // 半径 1 + height 的球面——30°N 处高出地表约 5.5 km，整片悬空。perPositionHeight
  // 让可视化器把开关透传给 PolygonGeometry，输出顶点留在输入半径上；判定仍走
  // geometryHugsGround（按输出顶点的大地高）。
  it('真椭球面输入（30°N，大地高 0）→ 输出顶点贴着椭球面（不再是 1 + height 球面）→ 1', () => {
    const { live, writes } = setup([
      new Entity({ polygon: { hierarchy: { positions: squareRing(110, 30, 0.1, onEllipsoid) }, perPositionHeight: true } }),
    ]);
    const prim = polygonOf(live());
    const positions = vertexPositions(prim, writes);
    expect(positions).toHaveLength(4);
    for (const p of positions) {
      expect(Math.abs(Cartesian3.magnitude(p) - 1), '输出顶点不在单位球面上').toBeGreaterThan(5e-4);
      expect(Math.abs(heightOf(p)), '输出顶点大地高（米）').toBeLessThan(1);
    }
    expect(biasFlag(writes, prim)).toBe(1);
  });

  it('输入抬到 500 m → 输出顶点大地高 ≈ 500 m（超出判定上限）→ 0', () => {
    const { live, writes } = setup([
      new Entity({ polygon: { hierarchy: { positions: squareRing(110, 30, 0.1, (lo, la) => onEllipsoid(lo, la, 500)) }, perPositionHeight: true } }),
    ]);
    const prim = polygonOf(live());
    for (const p of vertexPositions(prim, writes)) {
      expect(heightOf(p)).toBeGreaterThan(499);
      expect(heightOf(p)).toBeLessThan(501);
    }
    expect(biasFlag(writes, prim)).toBe(0);
  });

  it('height 被忽略；缺省与显式 false 逐位相同（旧契约不变）', () => {
    const ring = squareRing(110, 30, 0.1, onEllipsoid);
    const { live, writes } = setup([
      new Entity({ polygon: { hierarchy: { positions: ring }, perPositionHeight: true, height: 0.01 } }),
      new Entity({ polygon: { hierarchy: { positions: ring }, perPositionHeight: false } }),
      new Entity({ polygon: { hierarchy: { positions: ring } } }),
    ]);
    const [withHeight, explicitFalse, byDefault] = live();
    if (!withHeight || !explicitFalse || !byDefault) throw new Error('场上应有三个多边形');
    for (const p of vertexPositions(withHeight, writes)) expect(Math.abs(heightOf(p)), 'height 被忽略').toBeLessThan(1);
    expect(vertexPositions(explicitFalse, writes).map((p) => [p.x, p.y, p.z]))
      .toEqual(vertexPositions(byDefault, writes).map((p) => [p.x, p.y, p.z]));
    for (const p of vertexPositions(byDefault, writes)) expect(Math.abs(Cartesian3.magnitude(p) - 1)).toBeLessThan(1e-6);
    expect(biasFlag(writes, explicitFalse)).toBe(biasFlag(writes, byDefault));
  });

  it("与 heightReference: 'clampToGround' 同时给出：贴地优先（顶点贴到地形上，判定 → 1）", () => {
    const { live, writes } = setup(
      [new Entity({
        polygon: { hierarchy: { positions: squareRing(110, 30, 0.1, onEllipsoid) }, perPositionHeight: true, heightReference: 'clampToGround' },
      })],
      () => 1500,
    );
    const prim = polygonOf(live());
    for (const p of vertexPositions(prim, writes)) expect(heightOf(p), '贴地顶点大地高').toBeGreaterThan(1400);
    expect(biasFlag(writes, prim)).toBe(1);
  });
});

// ── ③ 贴地模式 ──────────────────────────────────────────────────────────────

describe("③ 贴地模式（heightReference: 'clampToGround'）", () => {
  it('有采样器：顶点贴到 1500 m 的地形上（远超判定上限）仍判地表 → 1', () => {
    const { live, writes } = setup([
      new Entity({ polyline: { positions: line(0), heightReference: 'clampToGround', sampleHeight: () => 1500 } }),
      new Entity({
        polygon: { hierarchy: { positions: squareRing(110, 30, 0.1) }, heightReference: 'clampToGround', sampleHeight: () => 1500 },
      }),
    ]);
    const prim = polylineOf(live());
    const heights = vertexPositions(prim, writes).map(heightOf);
    expect(heights.length).toBeGreaterThan(0);
    // 引擎贴地是「径向缩放 1 + h/R」约定，不等于大地高：1500 m 的径向高在 30°N 对应的
    // 大地高约 1498.6 m（差约 1.4 m，随纬度变）。这里只验证「确实贴到了 1500 m 的采样
    // 高度上」，容差取 2 m 盖住这层已知差异；偏置开关才是本用例的被测对象。
    for (const h of heights) expect(Math.abs(h - 1500), '贴地折线的输出顶点高程').toBeLessThan(2);
    expect(biasFlag(writes, prim)).toBe(1);
    const poly = polygonOf(live());
    for (const p of vertexPositions(poly, writes)) expect(heightOf(p), '贴地多边形的输出顶点高程').toBeGreaterThan(1000);
    expect(biasFlag(writes, poly)).toBe(1);
  });

  it('没有可用采样器（没有地形）：按输出顶点判——高度 0 → 1', () => {
    const { live, writes } = setup([
      new Entity({ polyline: { positions: line(0), heightReference: 'clampToGround' } }),
    ]);
    expect(biasFlag(writes, polylineOf(live()))).toBe(1);
  });
});

// ── ④ 轨迹 ──────────────────────────────────────────────────────────────────

describe('④ 轨迹（path）：与折线同一判定', () => {
  /** 沿经度每次采样东移 0.01°（约 1 km）的动态位置：非退化的两点轨迹。 */
  const moving = (heightM: number): CallbackProperty<Cartesian3> => {
    let step = 0;
    return new CallbackProperty(() => onEllipsoid(110 + 0.01 * ++step, 30, heightM));
  };

  it('空中轨迹 → 0；贴地轨迹 → 1', () => {
    const air = new Entity({ position: moving(10_000), path: { trailTime: 10 } });
    const ground = new Entity({ position: moving(0), path: { trailTime: 10 } });
    const { visualizer, writes } = setup([air, ground]);
    visualizer.update(T0); // 1 个采样点：只入史，不建图元
    expect(entryOf(visualizer, air).pathPrimitive).toBeNull();
    visualizer.update(T1); // 2 个采样点：建轨迹图元

    const airPath = entryOf(visualizer, air).pathPrimitive;
    const groundPath = entryOf(visualizer, ground).pathPrimitive;
    if (!airPath || !groundPath) throw new Error('两个实体都应已建轨迹图元');
    for (const p of vertexPositions(airPath, writes)) expect(heightOf(p), '空中轨迹的输出顶点').toBeGreaterThan(9999);
    expect(biasFlag(writes, airPath)).toBe(0);
    for (const p of vertexPositions(groundPath, writes)) expect(Math.abs(heightOf(p)), '贴地轨迹的输出顶点').toBeLessThan(1);
    expect(biasFlag(writes, groundPath)).toBe(1);
  });
});

// ── ⑤ 不经判定的图元 ────────────────────────────────────────────────────────

describe('⑤ 不经判定的图元：柱体 → 0', () => {
  it('柱体图元的模型 UBO 槽 data[39] 恒为 0（柱体立在地面也一样）', () => {
    const entity = new Entity({
      position: onEllipsoid(110, 30),
      cylinder: { length: 100, topRadius: 0, bottomRadius: 20 },
    });
    const { visualizer, writes } = setup([entity]);
    visualizer.update(T0);
    const cylinder = entryOf(visualizer, entity).cylinderPrimitive;
    if (!cylinder) throw new Error('柱体图元应已建');
    expect(biasFlag(writes, cylinder)).toBe(0);
  });
});

// ── ⑥ 模型 ──────────────────────────────────────────────────────────────────

/** 两个节点各一个三角形的 GLB：节点 0 不透明、节点 1 alphaMode = BLEND（半透明子图元）。 */
function twoNodeGlb(): ArrayBuffer {
  const triangle = new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer);
  const bin = new Uint8Array(2 * triangle.length);
  const views = [0, 1].map((i) => {
    bin.set(triangle, i * triangle.length);
    return { buffer: 0, byteOffset: i * triangle.length, byteLength: triangle.length };
  });
  return buildGlb(
    {
      asset: { version: '2.0' },
      scene: 0,
      scenes: [{ nodes: [0, 1] }],
      nodes: [{ mesh: 0 }, { mesh: 1 }],
      meshes: [
        { primitives: [{ attributes: { POSITION: 0 }, mode: 4, material: 0 }] },
        { primitives: [{ attributes: { POSITION: 1 }, mode: 4, material: 1 }] },
      ],
      materials: [
        { alphaMode: 'OPAQUE' },
        { alphaMode: 'BLEND', pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 0.5] } },
      ],
      accessors: [0, 1].map((i) => ({ bufferView: i, componentType: 5126, count: 3, type: 'VEC3' })),
      bufferViews: views,
      buffers: [{ byteLength: bin.length }],
    },
    bin,
  );
}

/** 页面通用写法：ENU(位置，米制) × glTF Y-up 修正（同 modelRtcPrecision.spec）。 */
function placeMatrix(positionMetres: Cartesian3): Matrix4 {
  const enu = Transforms.eastNorthUpToFixedFrame(positionMetres);
  return Matrix4.multiply(enu, Matrix4.fromRotationX(Math.PI / 2), new Matrix4());
}

/** 地面（米制 ECEF，真椭球高度 0）与 10 km 高空的原点。 */
const GROUND_M = Cartesian3.fromDegrees(110, 30, 0);
const AIR_M = Cartesian3.fromDegrees(110, 30, 10_000);

/** 直接加载一个真 Model（blob URL），取回子图元与记录型写入表。 */
async function loadModel(modelMatrix: Matrix4): Promise<{ model: Model; prims: Primitive[]; writes: Writes }> {
  const { context, writes } = stubContext();
  const host = {
    _context: context,
    primitives: { remove: () => undefined },
    addPrimitive: () => undefined,
    addTransparentPrimitive: () => undefined,
  } as unknown as ModelSceneHost & { _context: Context };
  const url = URL.createObjectURL(new Blob([twoNodeGlb()]));
  blobUrls.push(url);
  const model = await Model.fromGltfAsync({ url, scene: host, modelMatrix, scale: 1 / EARTH });
  const prims = (model as unknown as { _primitives: Primitive[] })._primitives;
  return { model, prims, writes };
}

describe('⑥ 模型（Model）：原点在地表附近 → 全部子图元开深度偏置', () => {
  it('原点在高度 0 → 全部子图元（含半透明）data[39] === 1，矩阵 RTC 的 flag 槽仍是 2', async () => {
    const { prims, writes } = await loadModel(placeMatrix(GROUND_M));
    expect(prims).toHaveLength(2);
    expect(prims.map((p) => p.translucent)).toEqual([false, true]);
    for (const prim of prims) {
      expect(prim.groundDepthBias).toBe(true);
      expect(biasFlag(writes, prim)).toBe(1);
      expect((written(writes, prim, '_modelUniformBuffer').data as Float32Array)[35]).toBe(2);
    }
  });

  it('原点在 10 km 高空 → 0', async () => {
    const { prims, writes } = await loadModel(placeMatrix(AIR_M));
    expect(prims).toHaveLength(2);
    for (const prim of prims) {
      expect(prim.groundDepthBias).toBe(false);
      expect(biasFlag(writes, prim)).toBe(0);
    }
  });

  it('applyModelMatrix()：从地面抬到 10 km → 变 0，每个子图元恰多写一次 UBO；原样重复调用不写', async () => {
    const { model, prims, writes } = await loadModel(placeMatrix(GROUND_M));
    const counts = (): number[] => prims.map((p) => written(writes, p, '_modelUniformBuffer').count);
    const flags = (): number[] => prims.map((p) => biasFlag(writes, p));
    const initial = counts();
    expect(initial).toEqual([1, 1]); // 构造时那一次下发
    expect(flags()).toEqual([1, 1]);

    model.applyModelMatrix(); // 原点没变 → 开关没变 → 不写
    expect(counts()).toEqual(initial);
    expect(flags()).toEqual([1, 1]);

    // 「每个模型每次只算一次」：两个子图元只做一次大地高换算
    const toGeodetic = vi.spyOn(Cartographic, 'fromCartesian');
    model.applyModelMatrix();
    expect(toGeodetic).toHaveBeenCalledTimes(1);
    toGeodetic.mockRestore();

    model.modelMatrix = placeMatrix(AIR_M); // 先设矩阵
    model.applyModelMatrix(); // 再刷新开关：true → false，每个子图元重传一次
    expect(counts()).toEqual([2, 2]);
    expect(flags()).toEqual([0, 0]);
    for (const prim of prims) {
      expect((written(writes, prim, '_modelUniformBuffer').data as Float32Array)[35]).toBe(2);
    }

    model.applyModelMatrix(); // 仍在空中 → 不写
    expect(counts()).toEqual([2, 2]);

    model.modelMatrix = placeMatrix(GROUND_M);
    model.applyModelMatrix(); // 落回地面：false → true
    expect(counts()).toEqual([3, 3]);
    expect(flags()).toEqual([1, 1]);
  });

  it('没有 f64 精确平移旁车的矩阵（fromArray）：用 f32 平移列判定，结论相同', async () => {
    const { model, prims, writes } = await loadModel(placeMatrix(GROUND_M));
    model.modelMatrix = Matrix4.fromArray(placeMatrix(AIR_M).values);
    expect(model.modelMatrix.exactTranslation).toBeNull();
    model.applyModelMatrix();
    for (const prim of prims) expect(biasFlag(writes, prim)).toBe(0);
    model.modelMatrix = Matrix4.fromArray(placeMatrix(GROUND_M).values);
    expect(model.modelMatrix.exactTranslation).toBeNull();
    model.applyModelMatrix();
    for (const prim of prims) expect(biasFlag(writes, prim)).toBe(1);
  });

  it('经 EntityVisualizer 的实体模型：加载完成后的下一帧即生效（高度 0 → 1；10 km → 0）', async () => {
    const loadSpy = vi.spyOn(Model, 'fromGltfAsync');
    const groundUrl = URL.createObjectURL(new Blob([twoNodeGlb()]));
    const airUrl = URL.createObjectURL(new Blob([twoNodeGlb()]));
    blobUrls.push(groundUrl, airUrl);
    const ground = new Entity({ position: onEllipsoid(110, 30), model: { uri: groundUrl } });
    const air = new Entity({ position: onEllipsoid(110, 30, 10_000), model: { uri: airUrl } });
    const { visualizer, writes } = setup([ground, air]);

    visualizer.update(T0); // 触发加载（此时子图元矩阵是单位阵：原点在地心 → 不偏置）
    expect(loadSpy).toHaveBeenCalledTimes(2);
    await Promise.all(loadSpy.mock.results.map((result) => result.value));
    for (let i = 0; i < 4; i++) await Promise.resolve(); // _updateModel 的 .then：entry.model = loaded
    visualizer.update(T1); // 位姿下发，applyModelMatrix 一并刷新开关

    const flagsOf = (entity: Entity): number[] => {
      const model = entryOf(visualizer, entity).model;
      if (!model) throw new Error('实体应已加载模型');
      return (model as unknown as { _primitives: Primitive[] })._primitives.map((p) => biasFlag(writes, p));
    };
    expect(flagsOf(ground)).toEqual([1, 1]);
    expect(flagsOf(air)).toEqual([0, 0]);
  });
});
