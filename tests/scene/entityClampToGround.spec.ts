/**
 * entityClampToGround.spec.ts – 引擎契约：实体图形级贴地
 * （`polyline.heightReference` / `polygon.heightReference` = `'clampToGround'`）
 * 真正接到几何，并在地形异步加载后自动重新贴地。
 *
 * 背景（2026-11-26）：`PolygonGeometry` / `PolylineGeometry` 早已支持
 * `heightReference` + `sampleHeight`，但 `EntityVisualizer._buildInto` 不读实体
 * 图形上的这几个字段——14_terrain / 19_demProfile 页的写法无效，线 / 面被画在
 * 输入位置（高度 0），地形加载后埋在山下。本 spec 钉死：
 *   ① 折线 / ② 多边形：贴地实体图元的每个顶点落在采样高程上；不带
 *      heightReference 时位置原样（半径 1）；
 *   ③ 'clampToGround' 但没有可用采样器 → 同 'none'，不抛错，也不轮询；
 *   ④ 不给 sampleHeight → 用 host.sampleTerrainHeight（图形自带的优先）；
 *   ⑤ 地形「后到」：采样从 0 变非 0，≥ 500 ms 后 update → 图元重建、顶点升到
 *      地形高程；地形不再变化则不再重建；
 *   ⑥ 500 ms 内多次 update 最多轮询一次；
 *   ⑦ 非贴地实体永不因轮询重建；实体级 heightReference（数字枚举）不让折线贴地；
 *   ⑧ 采样器抛异常：按不变处理、只警告一次、不影响其他实体；
 *   ⑨ 高程按 0.5 m 分桶：同桶不重建，跨桶才重建；
 *   ⑩ 输入顶点超过 64 个时按步长抽稀（每次轮询采样 ≤ 64 次）；
 *   ⑪ definitionChanged 触发的 _rebuild 行为不变（重建后仍贴地，签名重录）；
 *   ⑫ 同一实体的 polygon + polyline 都贴地：地形变化两者一起重建；
 *   ⑬ 签名在顶点的真实（大地）经纬度处采样；
 *   ⑭ maxEdgeLength 透传给几何工厂（写了原样传、不写不传；多边形传 0 与默认
 *      加密的索引数不同）；
 *   ⑮ 轮询只重采建几何时记下的探针：折线 positions 本帧解析为空不触发重建；
 *   ⑯ host 提供 terrainRenderVersion 时版本号拼在探针签名开头：探针采样值不变、
 *      版本号变 → 轮询重建一次；不提供时签名不带前缀（与之前逐位相同）；
 *   ⑰ 渲染集变化只在涉及到实体所在范围时才重贴地（方案 A 收尾）：host 提供
 *      terrainRenderChanges 时，版本号变了先按「变化范围 × 输入顶点包围盒」判定
 *      ——不相交（地球另一头）只换签名里的版本号、不重建；相交（含边界相触）
 *      重建一次；变化范围取不到（host 不提供 / 返回 null）→ 版本号一变就重建；
 *      同一次轮询里高程也变了仍重建；包围盒跨 ±180° 取最短经度弧（west > east
 *      不算不相交）；包围盒按贴地几何实际采样的球面弧外扩。
 *
 * 断言对象是「仍在场的图元」，并读回顶点数据：Context 用记录型桩，writeBuffer
 * 按目标 buffer 记下数据快照，经图元的私有 `_vertexBuffer` 取回（录制思路同
 * polylineScreenSpaceWidth.spec）。高程判据：每个顶点各自经纬度处的期望值
 * （采样器让高程沿经度线性变化，比常数高程更有判别力）。顶点存 f32，半径 1
 * 附近的量化误差换算成高程约 0.4 m，容差取 1 m。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity } from '../../src/dataSource/Entity';
import { HeightReference } from '../../src/dataSource/BillboardStyle';
import { Context } from '../../src/renderer/Context';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { PolygonGeometry } from '../../src/geometry/PolygonGeometry';
import { PolylineGeometry } from '../../src/geometry/PolylineGeometry';
import type { TerrainTileBounds } from '../../src/terrain/TerrainLayer';

const EARTH = 6378137.0;
const POLAR_RATIO = 6356752.3142 / 6378137.0;
const E2 = 1 - POLAR_RATIO * POLAR_RATIO;
/** 顶点缓冲步长：[px, py, pz, nx, ny, nz, u, v]（GeometryPipeline.VERTEX_STRIDE）。 */
const VERTEX_STRIDE = 8;
/** 高程断言容差（米）。 */
const HEIGHT_TOLERANCE_M = 1;
/** 首帧时刻与「地形变化后」的时刻：相隔 600 ms ≥ 500 ms，第二次 update 会轮询。 */
const T0 = 0.1;
const T1 = 0.7;
/** 每 600 ms 一帧的后续时刻（每次都会轮询）。 */
const LATER = [1.3, 1.9, 2.5, 3.1];

// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，stub 即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

afterEach(() => {
  vi.restoreAllMocks(); // console.warn 的 spy 不跨用例
});

// ── 夹具与数学判据 ───────────────────────────────────────────────────────────

/**
 * 单位球近似经纬度：模长恒为 1（'none' 断言「位置原样」要的就是半径 1）。
 * 注意 `latDeg` 是**地心纬度**（z = sin(lat)）；引擎贴地用的是**大地纬度**口径
 * （`Measure.clampToTerrain`：tanφ = z / ((1−e²)·hypot(x, y))），30° 处比地心
 * 纬度高约 0.17°。采样器收到的、以及 {@link lonLatDeg} 算出的，都是大地纬度
 * ——只按经度给高程的采样器不受影响，按纬度给高程的见用例 ⑬。
 */
const onSphere = (lonDeg: number, latDeg: number): Cartesian3 => {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  return new Cartesian3(
    Math.cos(lat) * Math.cos(lon),
    Math.cos(lat) * Math.sin(lon),
    Math.sin(lat)
  );
};

/** 以 (lon, lat) 为中心、半边长 dDeg（度）的 4 角环：[左下, 右下, 右上, 左上]。 */
const squareRing = (lon: number, lat: number, dDeg: number): Cartesian3[] => [
  onSphere(lon - dDeg, lat - dDeg),
  onSphere(lon + dDeg, lat - dDeg),
  onSphere(lon + dDeg, lat + dDeg),
  onSphere(lon - dDeg, lat + dDeg),
];

/** 贴地折线的输入点（lat 30° 一带；相邻点约 1°）。 */
const LINE = [onSphere(110, 30), onSphere(111, 30.2), onSphere(112, 30)];
/** 短折线：每段约 30 km，低于几何默认的沿地表加密阈值 → 'none' 时就是每段 4 顶点。 */
const SHORT_LINE = [onSphere(110, 30), onSphere(110.2, 30.2), onSphere(110.4, 30)];
/** 小方环（边长 19–22 km，同样低于默认加密阈值）与同心小洞：'none' 时各 4 顶点。 */
const RING = squareRing(110, 30, 0.1);
const HOLE = squareRing(110, 30, 0.03);
/** 采样器：高程沿经度线性变化（110° → 2100 m），每个顶点的期望值由自身经度算出。 */
const ramp = (lon: number): number => 1000 + 10 * lon;

const unit = (p: Cartesian3): Cartesian3 => {
  const magnitude = Cartesian3.magnitude(p);
  return new Cartesian3(p.x / magnitude, p.y / magnitude, p.z / magnitude);
};

/** 归一化 ECEF 点的大地经纬度（度）：与 `Measure.clampToTerrain` 同式（测试自己的判据）。 */
function lonLatDeg(p: Cartesian3): [number, number] {
  return [
    (Math.atan2(p.y, p.x) * 180) / Math.PI,
    (Math.atan2(p.z / (1 - E2), Math.hypot(p.x, p.y)) * 180) / Math.PI,
  ];
}

/**
 * 点相对 WGS84 椭球面的高度（米）= (|p| / 该纬度的椭球面半径 − 1) × 赤道半径。
 * 不能直接用 (|p| − 1)：椭球面半径随纬度变小（45° 约 0.9983），直接减 1 会差出
 * 上千米。
 */
function heightMetres(p: Cartesian3): number {
  const lat = (lonLatDeg(p)[1] * Math.PI) / 180;
  const sinLat = Math.sin(lat);
  const cosLat = Math.cos(lat);
  const n = 1 / Math.sqrt(1 - E2 * sinLat * sinLat);
  const surfaceRadius = n * Math.sqrt(cosLat * cosLat + (1 - E2) * (1 - E2) * sinLat * sinLat);
  return (Cartesian3.magnitude(p) / surfaceRadius - 1) * EARTH;
}

/** 断言 actual ≈ expected（高程，容差 HEIGHT_TOLERANCE_M）。 */
function expectNear(actual: number, expected: number, tag: string): void {
  expect(Math.abs(actual - expected), tag).toBeLessThan(HEIGHT_TOLERANCE_M);
}

/** 图元每个顶点的高程 ≈ expected(该顶点自己的经纬度)。 */
function expectHeights(
  positions: Cartesian3[],
  expected: (lonDeg: number, latDeg: number) => number,
  tag: string
): void {
  expect(positions.length, `${tag}：图元应有顶点`).toBeGreaterThan(0);
  positions.forEach((p, i) => {
    const [lon, lat] = lonLatDeg(p);
    expectNear(heightMetres(p), expected(lon, lat), `${tag}：顶点 ${i} 的高程`);
  });
}

/** 图元每个顶点都在单位球上（位置原样）。 */
function expectOnUnitSphere(positions: Cartesian3[], tag: string): void {
  expect(positions.length, `${tag}：图元应有顶点`).toBeGreaterThan(0);
  positions.forEach((p, i) => {
    expect(Math.abs(Cartesian3.magnitude(p) - 1), `${tag}：顶点 ${i} 的半径`).toBeLessThan(1e-6);
  });
}

/** 图元里与输入点同方向（单位向量距离 < 1e-6）的输出顶点。 */
const verticesAt = (positions: Cartesian3[], input: Cartesian3): Cartesian3[] => {
  const direction = unit(input);
  return positions.filter((p) => Cartesian3.distance(unit(p), direction) < 1e-6);
};

// ── 记录型桩 ─────────────────────────────────────────────────────────────────

interface BufferWrite {
  data: Float32Array | Uint32Array;
}
type Writes = Map<object, BufferWrite>;

/** 记录型桩 Context：writeBuffer 按目标 buffer 记下数据快照（回读图元顶点 / 索引用）。 */
function stubContext(): { context: Context; writes: Writes } {
  const writes: Writes = new Map();
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '' }),
    createTexture: () => ({ createView: () => ({}) }),
    queue: { writeTexture: () => undefined },
  };
  const context = {
    device,
    drawingBufferHeight: 800,
    writeBuffer: (buffer: object, _offset: number, data: Float32Array | Uint32Array) => {
      writes.set(buffer, { data: data.slice() });
    },
    createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
  return { context, writes };
}

interface Harness {
  visualizer: EntityVisualizer;
  added: Primitive[];
  removed: Primitive[];
  /** 仍在场景中的图元（已 remove 的不计），保持入场顺序。 */
  live: () => Primitive[];
  writes: Writes;
}

/**
 * 记录型 host：add* 入 added、primitives.remove 入 removed；`hostSample` 即场景缺省
 * 采样器，`hostVersion` 即地形渲染集版本号提供者，`hostChanges` 即「自某版本以来的
 * 渲染集变化范围」提供者——都可选，不传 = host 没有这项能力。
 */
function makeVisualizer(
  collection: EntityCollection,
  hostSample?: (lon: number, lat: number) => number,
  hostVersion?: () => number,
  hostChanges?: (sinceVersion: number) => TerrainTileBounds[] | null
): Harness {
  const { context, writes } = stubContext();
  const added: Primitive[] = [];
  const removed: Primitive[] = [];
  const host: EntityVisualizerHost = {
    primitives: {
      remove: (p: Primitive) => {
        removed.push(p);
      },
    } as unknown as PrimitiveCollection,
    addPrimitive: (p) => added.push(p),
    addTransparentPrimitive: (p) => added.push(p),
    camera: { position: new Cartesian3(2, 0, 0), frustum: { fov: 1 } },
    viewportHeightPx: 800,
    ...(hostSample ? { sampleTerrainHeight: hostSample } : {}),
    ...(hostVersion ? { terrainRenderVersion: hostVersion } : {}),
    ...(hostChanges ? { terrainRenderChanges: hostChanges } : {}),
  };
  const visualizer = new EntityVisualizer(context, collection, host);
  const live = (): Primitive[] => added.filter((p) => !removed.includes(p));
  return { visualizer, added, removed, live, writes };
}

/** 建集合 + 可视化器并挂上实体（构造即建几何：added 此刻已有图元）。 */
function setup(
  entities: Entity[],
  hostSample?: (lon: number, lat: number) => number,
  hostVersion?: () => number,
  hostChanges?: (sinceVersion: number) => TerrainTileBounds[] | null
): Harness {
  const collection = new EntityCollection();
  for (const entity of entities) collection.add(entity);
  return makeVisualizer(collection, hostSample, hostVersion, hostChanges);
}

/** 唯一在场的图元。 */
function onlyLive(primitives: Primitive[]): Primitive {
  expect(primitives, '场上应恰有 1 个图元').toHaveLength(1);
  return primitives[0];
}

/** 场上（仍在场的图元）里的多边形：opaque 路由；polyline 恒 translucent，借此区分。 */
function polygonOf(primitives: Primitive[]): Primitive {
  const found = primitives.find((p) => !p.translucent);
  expect(found, '场上应有 opaque 多边形').toBeDefined();
  return found as Primitive;
}

/** 场上（仍在场的图元）里的折线：恒 translucent。 */
function polylineOf(primitives: Primitive[]): Primitive {
  const found = primitives.find((p) => p.translucent);
  expect(found, '场上应有 translucent 折线').toBeDefined();
  return found as Primitive;
}

/** 图元某个 buffer（私有字段 `_vertexBuffer` / `_indexBuffer`）最后一次下发的数据。 */
function written(writes: Writes, primitive: Primitive, field: string): Float32Array | Uint32Array {
  const buffer = (primitive as unknown as Record<string, object>)[field];
  const write = writes.get(buffer);
  if (!write) throw new Error(`图元的 ${field} 数据未下发（桩 Context 没记到 writeBuffer）`);
  return write.data;
}

/** 图元的顶点位置（按顶点缓冲顺序）。 */
function vertexPositions(primitive: Primitive, writes: Writes): Cartesian3[] {
  const v = written(writes, primitive, '_vertexBuffer') as Float32Array;
  const positions: Cartesian3[] = [];
  for (let o = 0; o + 2 < v.length; o += VERTEX_STRIDE) {
    positions.push(new Cartesian3(v[o], v[o + 1], v[o + 2]));
  }
  return positions;
}

// ── ① 折线 ──────────────────────────────────────────────────────────────────

describe('① 折线：heightReference: clampToGround 接到几何', () => {
  it('带采样器：每个顶点（含沿线加密出的中间点）落在采样高程上', () => {
    const { live, writes } = setup([
      new Entity({
        polyline: {
          positions: LINE,
          heightReference: 'clampToGround',
          sampleHeight: (lon) => ramp(lon),
        },
      }),
    ]);
    const positions = vertexPositions(onlyLive(live()), writes);
    // 判据对每个顶点成立，不依赖几何内部沿线加密出多少个中间点。
    expectHeights(positions, (lon) => ramp(lon), '贴地折线');
    // 输入顶点本身也在场（不是只有加密点）。
    for (const input of LINE) {
      const found = verticesAt(positions, input);
      expect(found.length, '输入顶点应出现在图元里').toBeGreaterThan(0);
      for (const p of found) expectNear(heightMetres(p), ramp(lonLatDeg(input)[0]), '贴地折线的输入顶点');
    }
  });

  it.each([
    { name: '不写 heightReference', heightReference: undefined },
    { name: "显式 'none'", heightReference: 'none' as const },
  ])('不带贴地（$name）：位置原样（半径 1），给了采样器也不贴地', ({ heightReference }) => {
    const sampler = vi.fn(() => 1500);
    const { live, writes } = setup([
      new Entity({ polyline: { positions: SHORT_LINE, heightReference, sampleHeight: sampler } }),
    ]);
    const positions = vertexPositions(onlyLive(live()), writes);
    expect(positions).toHaveLength((SHORT_LINE.length - 1) * 4);
    expectOnUnitSphere(positions, '不贴地折线');
    expect(sampler).not.toHaveBeenCalled();
  });
});

// ── ② 多边形 ────────────────────────────────────────────────────────────────

describe('② 多边形：heightReference: clampToGround 接到几何', () => {
  it('外环与洞的每个顶点贴到采样高程（polygon.height 被忽略）', () => {
    const { live, writes } = setup([
      new Entity({
        polygon: {
          hierarchy: { positions: RING, holes: [HOLE] },
          height: 0.5,
          heightReference: 'clampToGround',
          sampleHeight: (lon) => ramp(lon),
        },
      }),
    ]);
    const positions = vertexPositions(onlyLive(live()), writes);
    // 只断言环顶点（不依赖几何内部是否在三角内部加密）。
    for (const input of [...RING, ...HOLE]) {
      const found = verticesAt(positions, input);
      expect(found.length, '环顶点应出现在图元里').toBeGreaterThan(0);
      for (const p of found) expectNear(heightMetres(p), ramp(lonLatDeg(p)[0]), '多边形环顶点高程');
    }
  });

  it.each([
    { name: '不写 heightReference', heightReference: undefined },
    { name: "显式 'none'", heightReference: 'none' as const },
  ])('不带贴地（$name）：位置原样（半径 1），给了采样器也不贴地', ({ heightReference }) => {
    const sampler = vi.fn(() => 1500);
    const { live, writes } = setup([
      new Entity({
        polygon: { hierarchy: { positions: RING }, heightReference, sampleHeight: sampler },
      }),
    ]);
    const positions = vertexPositions(onlyLive(live()), writes);
    expect(positions).toHaveLength(RING.length);
    expectOnUnitSphere(positions, '不贴地多边形');
    expect(sampler).not.toHaveBeenCalled();
  });
});

// ── ③ 没有可用采样器 ────────────────────────────────────────────────────────

describe("③ 'clampToGround' 但没有可用采样器 → 同 'none'", () => {
  it('host 也没有 sampleTerrainHeight：不抛错、位置原样、不轮询重建', () => {
    const collection = new EntityCollection();
    collection.add(new Entity({ polyline: { positions: SHORT_LINE, heightReference: 'clampToGround' } }));
    collection.add(new Entity({ polygon: { hierarchy: { positions: RING }, heightReference: 'clampToGround' } }));
    let harness: Harness | undefined;
    expect(() => {
      harness = makeVisualizer(collection);
    }).not.toThrow();
    if (!harness) throw new Error('可视化器未创建');

    expect(harness.added).toHaveLength(2);
    for (const primitive of harness.live()) {
      expectOnUnitSphere(vertexPositions(primitive, harness.writes), '无采样器的贴地图形');
    }
    for (const t of [T0, T1, ...LATER]) harness.visualizer.update(t);
    expect(harness.added).toHaveLength(2); // 没有采样器就没有可比较的签名 → 从不重建
  });
});

// ── ④ 场景缺省采样器 ────────────────────────────────────────────────────────

describe('④ 不给 sampleHeight 时用 host.sampleTerrainHeight', () => {
  it('图形自带采样器优先；缺省采样器的地形后到同样触发重建', () => {
    let hostTerrain = 900;
    const hostSample = vi.fn(() => hostTerrain);
    const { visualizer, added, removed, live, writes } = setup(
      [
        new Entity({ polygon: { hierarchy: { positions: RING }, heightReference: 'clampToGround' } }),
        new Entity({
          polygon: {
            hierarchy: { positions: RING },
            heightReference: 'clampToGround',
            sampleHeight: () => 700,
          },
        }),
      ],
      hostSample
    );
    const [implicit, explicit] = live();
    expect(hostSample.mock.calls.length, '缺省采样器应被调用').toBeGreaterThan(0);
    expectHeights(vertexPositions(implicit, writes), () => 900, '缺省采样器');
    expectHeights(vertexPositions(explicit, writes), () => 700, '图形自带采样器');

    hostTerrain = 1200;
    visualizer.update(T1);
    // live() 按入场顺序：自带采样器的图元没动排在前，缺省采样器的新图元在后。
    expect(live()).toHaveLength(2);
    const [explicitAgain, rebuiltImplicit] = live();
    expect(explicitAgain).toBe(explicit); // 自带采样器的实体：地形（对它而言）没变
    expect(rebuiltImplicit).not.toBe(implicit);
    expect(removed).toEqual([implicit]);
    expect(added).toHaveLength(3);
    expectHeights(vertexPositions(rebuiltImplicit, writes), () => 1200, '缺省采样器地形后到');
  });
});

// ── ⑤⑥⑨⑩ 轮询：重建时机 ───────────────────────────────────────────────────

describe('⑤ 地形后到：节流轮询到高程签名变化即重建', () => {
  it('先按 0 高建几何，采样变非 0 后 ≥ 500 ms 的 update 重建图元并升到地形高程；地形不再变化则不再重建', () => {
    let terrain = 0;
    const sample = vi.fn(() => terrain);
    const { visualizer, added, removed, live, writes } = setup([
      new Entity({ polyline: { positions: LINE, heightReference: 'clampToGround', sampleHeight: sample } }),
    ]);
    const first = onlyLive(live());
    expectHeights(vertexPositions(first, writes), () => 0, '地形未到');
    visualizer.consumeChange(); // 清掉初始构建的脏标记

    visualizer.update(T0); // 首帧轮询：签名未变
    expect(visualizer.consumeChange()).toBe(false);
    expect(added).toHaveLength(1);

    terrain = 1500;
    visualizer.update(T1); // 距上次轮询 600 ms → 轮询 → 签名变 → 重建
    const second = onlyLive(live());
    expect(second).not.toBe(first);
    expect(removed).toEqual([first]);
    expect(second.show).toBe(true);
    expect(visualizer.consumeChange()).toBe(true); // 重建置脏（P2-5 按需渲染重绘一帧）
    expectHeights(vertexPositions(second, writes), () => 1500, '地形到后');

    for (const t of LATER) visualizer.update(t); // 每帧都隔 600 ms → 每帧都轮询
    expect(added).toHaveLength(2); // 签名稳定：重建次数有上限（这里恰为 1）
    expect(visualizer.consumeChange()).toBe(false);
  });
});

describe('⑥ 轮询节流：每个实体最多每 500 ms 一次', () => {
  it('500 ms 内连续 update 多次最多轮询一次', () => {
    let terrain = 0;
    const sample = vi.fn(() => terrain);
    const { visualizer, added } = setup([
      new Entity({ polyline: { positions: LINE, heightReference: 'clampToGround', sampleHeight: sample } }),
    ]);
    visualizer.update(T0); // 轮询 1 次
    const pollsAfterFirstFrame = sample.mock.calls.length;
    expect(pollsAfterFirstFrame, '首帧应轮询').toBeGreaterThan(0);

    terrain = 1500;
    for (const t of [0.2, 0.3, 0.59]) visualizer.update(t);
    expect(sample).toHaveBeenCalledTimes(pollsAfterFirstFrame); // 500 ms 窗口内一次都没轮询
    expect(added).toHaveLength(1); // 旧图元仍在，没重建

    visualizer.update(0.61); // 距上次轮询 510 ms
    expect(sample.mock.calls.length).toBeGreaterThan(pollsAfterFirstFrame);
    expect(added).toHaveLength(2);
  });
});

describe('⑨ 高程按 0.5 m 分桶', () => {
  it('同桶内变化不重建，跨桶才重建', () => {
    let terrain = 1000.0; // 桶 2000
    const { visualizer, added } = setup([
      new Entity({ polyline: { positions: LINE, heightReference: 'clampToGround', sampleHeight: () => terrain } }),
    ]);
    visualizer.update(T0);
    terrain = 1000.2; // 2000.4 → 仍是桶 2000
    visualizer.update(T1);
    expect(added).toHaveLength(1);

    terrain = 1000.4; // 2000.8 → 桶 2001
    visualizer.update(LATER[0]);
    expect(added).toHaveLength(2);
  });
});

describe('⑩ 输入顶点超过 64 个时按步长抽稀', () => {
  it('每次轮询的采样调用不超过 64 次', () => {
    const many = Array.from({ length: 200 }, (_, i) => onSphere(100 + i * 0.01, 10));
    const sample = vi.fn(() => 0);
    const { visualizer, added } = setup([
      new Entity({ polyline: { positions: many, heightReference: 'clampToGround', sampleHeight: sample } }),
    ]);
    sample.mockClear(); // 清掉建几何（沿线加密）时的调用，只数轮询
    visualizer.update(T0);
    const calls = sample.mock.calls.length;
    expect(calls, '首帧应轮询').toBeGreaterThan(0);
    expect(calls, '轮询的采样次数应抽稀到 ≤ 64').toBeLessThanOrEqual(64);
    expect(added).toHaveLength(1);
  });
});

// ── ⑦ 非贴地实体 ───────────────────────────────────────────────────────────

describe('⑦ 非贴地实体不轮询、不重建', () => {
  /** 白盒读取：实体的地形轮询探针（null = 不轮询）。 */
  const probesOf = (visualizer: EntityVisualizer, entity: Entity): unknown =>
    (
      visualizer as unknown as { _visuals: Map<Entity, { clampProbes: unknown }> }
    )._visuals.get(entity)?.clampProbes;

  it('没有 heightReference：场景地形怎么变都不重建，也不用场景采样器', () => {
    let terrain = 0;
    const hostSample = vi.fn(() => terrain);
    const plainLine = new Entity({ polyline: { positions: SHORT_LINE } });
    const plainPolygon = new Entity({ polygon: { hierarchy: { positions: RING } } });
    const { visualizer, added, live, writes } = setup([plainLine, plainPolygon], hostSample);
    terrain = 1500;
    for (const t of [T0, T1, ...LATER]) visualizer.update(t);

    expect(added).toHaveLength(2);
    for (const primitive of live()) {
      expectOnUnitSphere(vertexPositions(primitive, writes), '非贴地图形');
    }
    expect(hostSample).not.toHaveBeenCalled();
    expect(probesOf(visualizer, plainLine), '非贴地折线不应有轮询探针').toBeNull();
    expect(probesOf(visualizer, plainPolygon), '非贴地多边形不应有轮询探针').toBeNull();
  });

  it('实体级 heightReference（数字枚举，只管点 / 标注）不让折线贴地', () => {
    let terrain = 0;
    const { visualizer, added, live, writes } = setup(
      [
        new Entity({
          position: onSphere(110, 30),
          heightReference: HeightReference.CLAMP_TO_GROUND,
          polyline: { positions: SHORT_LINE },
        }),
      ],
      () => terrain
    );
    terrain = 1500;
    for (const t of [T0, T1, ...LATER]) visualizer.update(t);

    expect(added).toHaveLength(1);
    expectOnUnitSphere(vertexPositions(onlyLive(live()), writes), '实体级 heightReference 下的折线');
  });
});

// ── ⑧ 采样器抛异常 ─────────────────────────────────────────────────────────

describe('⑧ 采样回调抛异常', () => {
  it('按不变处理、每个实体只警告一次、不影响其他实体', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    let brokenLater = false;
    let terrain = 0;
    const alwaysThrows = (): number => {
      throw new Error('terrain service down');
    };
    const { visualizer, added, removed, live, writes } = setup([
      // 一开始就坏：建几何时退回不贴地。
      new Entity({ polyline: { positions: SHORT_LINE, heightReference: 'clampToGround', sampleHeight: alwaysThrows } }),
      // 先好后坏：坏掉之后保持原样。
      new Entity({
        polyline: {
          positions: SHORT_LINE,
          heightReference: 'clampToGround',
          sampleHeight: () => {
            if (brokenLater) throw new Error('boom later');
            return 800;
          },
        },
      }),
      // 正常实体：照常随地形重建。
      new Entity({ polyline: { positions: SHORT_LINE, heightReference: 'clampToGround', sampleHeight: () => terrain } }),
    ]);
    expect(warn).toHaveBeenCalledTimes(1); // 只有一个实体在建几何时撞上异常

    visualizer.update(T0);
    expect(warn).toHaveBeenCalledTimes(1);
    brokenLater = true;
    terrain = 1500;

    for (const t of [T1, ...LATER]) {
      expect(() => visualizer.update(t)).not.toThrow(); // 一帧的异常不中断整个场景
    }
    expect(warn).toHaveBeenCalledTimes(2); // 第二个实体也只警告这一次，之后不再刷

    const [broken, flaky, healthy] = live();
    expect(added).toHaveLength(4); // 初建 3 + 正常实体重建 1；两个坏采样器的实体从未重建
    expect(removed).toHaveLength(1);
    expectOnUnitSphere(vertexPositions(broken, writes), '采样器一直抛异常的折线');
    expectHeights(vertexPositions(flaky, writes), () => 800, '采样器后来抛异常的折线');
    expectHeights(vertexPositions(healthy, writes), () => 1500, '正常折线');
  });
});

// ── ⑪⑫ definitionChanged / 多图形 ─────────────────────────────────────────

describe('⑪ definitionChanged 触发的 _rebuild 行为不变', () => {
  it('显隐切换的重建按当前地形贴地，并重录签名（不会紧接着再因地形变化重建一次）', () => {
    let terrain = 0;
    const entity = new Entity({
      polyline: { positions: LINE, heightReference: 'clampToGround', sampleHeight: () => terrain },
    });
    const { visualizer, added, live, writes } = setup([entity]);
    const first = onlyLive(live());

    terrain = 1500;
    entity.show = false; // definitionChanged → _rebuild：用当前地形重建
    const hidden = onlyLive(live());
    expect(hidden).not.toBe(first);
    expectHeights(vertexPositions(hidden, writes), () => 1500, 'definitionChanged 重建');
    expect(added).toHaveLength(2);

    visualizer.update(T0); // 折线显隐由逐帧门控同步；签名已在重建时重录 → 不再重建
    expect(hidden.show).toBe(false);
    expect(added).toHaveLength(2);

    terrain = 0;
    entity.show = true;
    visualizer.update(LATER[0]);
    const shown = onlyLive(live());
    expect(shown.show).toBe(true);
    expectHeights(vertexPositions(shown, writes), () => 0, '切回显示');
    expect(added).toHaveLength(3);
  });

  it('换 polyline 图形对象（新的采样器）：按新采样器贴地，之后的轮询也用新采样器', () => {
    let secondTerrain = 2000;
    const entity = new Entity({ polyline: { positions: LINE, heightReference: 'clampToGround', sampleHeight: () => 0 } });
    const { visualizer, added, live, writes } = setup([entity]);
    expectHeights(vertexPositions(onlyLive(live()), writes), () => 0, '旧采样器');

    entity.polyline = {
      positions: LINE,
      heightReference: 'clampToGround',
      sampleHeight: () => secondTerrain,
    };
    expectHeights(vertexPositions(onlyLive(live()), writes), () => 2000, '新采样器');
    expect(added).toHaveLength(2);

    secondTerrain = 2500;
    visualizer.update(T0);
    expect(added).toHaveLength(3);
    expectHeights(vertexPositions(onlyLive(live()), writes), () => 2500, '新采样器地形变化');
  });
});

describe('⑫ 同一实体的 polygon + polyline 都贴地', () => {
  it('地形变化：两个图元一起重建并升到地形高程，旧图元移除', () => {
    let terrain = 0;
    const sample = (): number => terrain;
    const { visualizer, added, removed, live, writes } = setup([
      new Entity({
        polygon: { hierarchy: { positions: RING }, heightReference: 'clampToGround', sampleHeight: sample },
        polyline: { positions: SHORT_LINE, heightReference: 'clampToGround', sampleHeight: sample },
      }),
    ]);
    const [polygonBefore, polylineBefore] = [polygonOf(live()), polylineOf(live())];
    expectHeights(vertexPositions(polygonBefore, writes), () => 0, '多边形（地形未到）');
    expectHeights(vertexPositions(polylineBefore, writes), () => 0, '折线（地形未到）');

    terrain = 1500;
    visualizer.update(T1);
    const [polygonAfter, polylineAfter] = [polygonOf(live()), polylineOf(live())];
    expect(polygonAfter).not.toBe(polygonBefore);
    expect(polylineAfter).not.toBe(polylineBefore);
    expect(removed).toEqual([polygonBefore, polylineBefore]);
    expect(added).toHaveLength(4);
    expect(live()).toHaveLength(2);
    expectHeights(vertexPositions(polygonAfter, writes), () => 1500, '多边形（地形到后）');
    expectHeights(vertexPositions(polylineAfter, writes), () => 1500, '折线（地形到后）');
  });
});

// ── ⑬ 签名的采样点 ─────────────────────────────────────────────────────────

describe('⑬ 签名在顶点的真实（大地）经纬度处采样', () => {
  it('地形只出现在一条窄纬度带里：按引擎的大地纬度取点才能发现（地心纬度约差 0.17°，会漏掉）', () => {
    // 采样器收到的是引擎口径的大地纬度（Measure.clampToTerrain 同式，见 lonLatDeg）。
    // 夹具是地心纬度 29.9° / 30.1° 的点，换算成引擎口径：底边 ≈ 30.07°、顶边
    // ≈ 30.27°。窄带只围住顶边（±0.05°），由顶边的实际纬度推出，不写死数字。
    const topLat = lonLatDeg(RING[2])[1];
    const bottomLat = lonLatDeg(RING[0])[1];
    const bandLo = topLat - 0.05;
    const bandHi = topLat + 0.05;
    // 自检：带子必须能把两种口径区分开——地心口径（asin(z)，即夹具的 latDeg）
    // 下顶边的纬度得落在带外，否则本用例失去判别力（夹具改了纬度时会在这里
    // 报出来）。
    const topGeocentric = (Math.asin(RING[2].z) * 180) / Math.PI;
    expect(bandLo).toBeGreaterThan(topGeocentric);
    expect(bandLo).toBeGreaterThan(bottomLat);
    expect(topLat).toBeGreaterThan(bandLo);
    expect(topLat).toBeLessThan(bandHi);

    let arrived = false;
    const banded = (_lon: number, lat: number): number =>
      arrived && lat > bandLo && lat < bandHi ? 1500 : 0;
    const { visualizer, added, live, writes } = setup([
      new Entity({ polygon: { hierarchy: { positions: RING }, heightReference: 'clampToGround', sampleHeight: banded } }),
    ]);
    expectHeights(vertexPositions(onlyLive(live()), writes), () => 0, '窄带地形未到');

    arrived = true;
    visualizer.update(T1);
    expect(added).toHaveLength(2); // 签名采到了窄带 → 重建（按地心纬度取点会漏掉）
    const positions = vertexPositions(onlyLive(live()), writes);
    // 顶边在带里 → 1500；底边不在 → 0。
    for (const top of [RING[2], RING[3]]) {
      const found = verticesAt(positions, top);
      expect(found.length, '顶边顶点应出现在图元里').toBeGreaterThan(0);
      for (const p of found) expectNear(heightMetres(p), 1500, '窄带内的环顶点');
    }
    for (const bottom of [RING[0], RING[1]]) {
      const found = verticesAt(positions, bottom);
      expect(found.length, '底边顶点应出现在图元里').toBeGreaterThan(0);
      for (const p of found) expectNear(heightMetres(p), 0, '窄带外的环顶点');
    }
  });
});

// ── ⑭ maxEdgeLength 透传 ────────────────────────────────────────────────────

/** 几何工厂某次调用收到的选项对象（断言「有哪些键」用；没传第二个参数时为空对象）。 */
function optionsOf(call: readonly unknown[] | undefined): Record<string, unknown> {
  if (!call) throw new Error('几何工厂没有被调用');
  return (call[1] as Record<string, unknown> | undefined) ?? {};
}

describe('⑭ maxEdgeLength 透传给几何工厂', () => {
  it('写了原样传、不写就没有这个键；不带贴地字段的实体传给几何的选项与旧实现逐键相同', () => {
    // 只看工厂收到的选项（不依赖几何类对 maxEdgeLength 的具体实现）。
    const polygonBuild = vi.spyOn(PolygonGeometry, 'fromCartesianPositions');
    const polylineBuild = vi.spyOn(PolylineGeometry, 'fromCartesianPositions');
    setup([
      // 贴地 + maxEdgeLength：原样透传（没有采样器 → 不写 sampleHeight 键）。
      new Entity({ polygon: { hierarchy: { positions: RING }, heightReference: 'clampToGround', maxEdgeLength: 0 } }),
      new Entity({ polyline: { positions: SHORT_LINE, heightReference: 'clampToGround', maxEdgeLength: 12345 } }),
      // 不写 maxEdgeLength：没有这个键（用几何类默认值）。
      new Entity({ polygon: { hierarchy: { positions: RING }, heightReference: 'clampToGround' } }),
      new Entity({ polyline: { positions: SHORT_LINE, heightReference: 'clampToGround' } }),
      // 完全不带贴地字段的实体：选项与旧实现逐键相同。
      new Entity({ polygon: { hierarchy: { positions: RING }, height: 0.01 } }),
      new Entity({ polyline: { positions: SHORT_LINE, width: 3 } }),
    ]);

    // toStrictEqual：值为 undefined 的键也算差异（钉住「不写则不传」）。
    expect(polygonBuild.mock.calls.map(optionsOf)).toStrictEqual([
      { height: 0, holes: [], heightReference: 'clampToGround', maxEdgeLength: 0 },
      { height: 0, holes: [], heightReference: 'clampToGround' },
      { height: 0.01, holes: [] },
    ]);
    expect(polylineBuild.mock.calls.map(optionsOf)).toStrictEqual([
      { screenSpaceWidth: true, heightReference: 'clampToGround', maxEdgeLength: 12345 },
      { screenSpaceWidth: true, heightReference: 'clampToGround' },
      { screenSpaceWidth: true },
    ]);
  });

  it('效果：大多边形 / 长折线传 0 与不传的索引数不同，且各与直接调用几何的结果相同', () => {
    // 边长约 390–590 km，远超几何类默认的最长边上限 → 不传（默认加密）时三角形更多。
    const BIG_RING = squareRing(110, 30, 2);
    const indexCountOf = (primitive: Primitive): number =>
      (primitive as unknown as { _indexCount: number })._indexCount;
    const entityIndexCount = (maxEdgeLength?: number): number => {
      const { live } = setup([
        new Entity({
          polygon: {
            hierarchy: { positions: BIG_RING },
            ...(maxEdgeLength !== undefined ? { maxEdgeLength } : {}),
          },
        }),
      ]);
      return indexCountOf(onlyLive(live()));
    };

    const withZero = entityIndexCount(0);
    const withDefault = entityIndexCount();
    // 与直接调用几何逐项相等：透传正确，且不依赖几何类默认值 / 细分次数的具体取值。
    expect(withZero).toBe(PolygonGeometry.fromCartesianPositions(BIG_RING, { maxEdgeLength: 0 }).indexCount);
    expect(withDefault).toBe(PolygonGeometry.fromCartesianPositions(BIG_RING).indexCount);
    expect(withDefault).toBeGreaterThan(withZero);

    // 折线同理：默认模式按每段 50 km 的地面弧长上限沿弧加密，0 关闭。
    const LONG_LINE = [onSphere(110, 30), onSphere(112, 30)]; // 约 190 km
    const polylineIndexCount = (maxEdgeLength?: number): number => {
      const { live } = setup([
        new Entity({
          polyline: {
            positions: LONG_LINE,
            ...(maxEdgeLength !== undefined ? { maxEdgeLength } : {}),
          },
        }),
      ]);
      return indexCountOf(onlyLive(live()));
    };
    const lineZero = polylineIndexCount(0);
    const lineDefault = polylineIndexCount();
    expect(lineZero).toBe(
      PolylineGeometry.fromCartesianPositions(LONG_LINE, { screenSpaceWidth: true, maxEdgeLength: 0 }).indexCount
    );
    expect(lineDefault).toBe(
      PolylineGeometry.fromCartesianPositions(LONG_LINE, { screenSpaceWidth: true }).indexCount
    );
    expect(lineDefault).toBeGreaterThan(lineZero);
  });
});

// ── ⑮ 轮询与本帧解析结果无关 ────────────────────────────────────────────────

/**
 * 可切到「本帧解析为空」的最小 Property 形状（同 entityPolylineShow.spec 的
 * SwitchablePositions）——遥测丢帧时页面回调返回 undefined 的形态。「解析为空」
 * 超出 PropertyOrValue 的类型约定，边界用例，刻意为之。
 */
class DroppablePositions {
  current: Cartesian3[] | undefined = LINE;

  getValue(): Cartesian3[] {
    return this.current as Cartesian3[];
  }
}

describe('⑮ 折线 positions 本帧解析为空：地形轮询不受影响', () => {
  it('地形没变的空帧不重建，旧图元仍在场（轮询只重采建几何时记下的探针，不重新解析位置）', () => {
    const positions = new DroppablePositions();
    const { visualizer, added, removed } = setup([
      new Entity({
        polyline: { positions, heightReference: 'clampToGround', sampleHeight: () => 0 },
      }),
    ]);
    positions.current = undefined;
    for (const t of [T0, T1, ...LATER]) visualizer.update(t); // 每帧都轮询

    expect(added).toHaveLength(1);
    expect(removed).toHaveLength(0);
  });
});

// ── ⑯ 地形渲染集版本号进签名 ────────────────────────────────────────────────

describe('⑯ 地形渲染集版本号（host.terrainRenderVersion）拼进探针签名', () => {
  /** 白盒：实体建几何 / 上次轮询时记下的地形签名（见 `EntityPrimitives.clampSignature`）。 */
  const signatureOf = (visualizer: EntityVisualizer, entity: Entity): string | null =>
    (
      visualizer as unknown as { _visuals: Map<Entity, { clampSignature: string | null }> }
    )._visuals.get(entity)?.clampSignature ?? null;

  it('探针采样值不变、版本号变 → 轮询重建一次；重建重录签名后不再重建', () => {
    // 背景：贴地按被渲染的地形面采样，但高程签名按 0.5 m 分桶——LOD 换层后
    // 探针处的高程可能恰好没变（这里干脆恒为 1500），只看采样值线就留在旧面上。
    let version = 3;
    const sample = vi.fn((): number => 1500);
    const { visualizer, added, removed, live, writes } = setup(
      [
        new Entity({
          polyline: { positions: SHORT_LINE, heightReference: 'clampToGround', sampleHeight: sample },
        }),
      ],
      undefined,
      () => version
    );
    const first = onlyLive(live());
    visualizer.consumeChange(); // 清掉初始构建的脏标记

    visualizer.update(T0); // 首帧轮询：版本与采样都没变
    expect(added).toHaveLength(1);

    version = 4; // LOD 切换 / 粗层回退块离开：被渲染的面换了
    visualizer.update(T1);
    const second = onlyLive(live());
    expect(second).not.toBe(first);
    expect(removed).toEqual([first]);
    expect(added).toHaveLength(2);
    expect(visualizer.consumeChange()).toBe(true); // 重建置脏（按需渲染重绘一帧）
    expectHeights(vertexPositions(second, writes), () => 1500, '版本变化后重建');

    for (const t of LATER) visualizer.update(t); // 版本稳定：重建时重录的签名不再触发
    expect(added).toHaveLength(2);
  });

  it('版本号在签名开头（`<version>|<高程签名>`）；host 不提供时签名不带前缀，与之前逐位相同', () => {
    const clampedLine = (): Entity =>
      new Entity({
        polyline: { positions: SHORT_LINE, heightReference: 'clampToGround', sampleHeight: () => 1500 },
      });

    const plain = clampedLine();
    const without = setup([plain]);
    const signatureWithout = signatureOf(without.visualizer, plain);
    if (signatureWithout === null) throw new Error('贴地折线应记下地形签名');
    expect(signatureWithout).not.toContain('|'); // 没有版本前缀：签名就是高程签名本身

    const versioned = clampedLine();
    const withVersion = setup([versioned], undefined, () => 7);
    expect(signatureOf(withVersion.visualizer, versioned)).toBe(`7|${signatureWithout}`);
  });
});

// ── ⑰ 渲染集变化按范围判定 ──────────────────────────────────────────────────

describe('⑰ 渲染集变化只在涉及到实体所在范围时才重贴地', () => {
  /** 白盒：实体的地形签名 / 上次判定时的渲染集版本号 / 判定范围（见 `EntityPrimitives`）。 */
  type ClampEntry = { clampSignature: string | null; clampRenderVersion: number; clampProbeBounds: TerrainTileBounds | null };
  const entryOf = (visualizer: EntityVisualizer, entity: Entity): ClampEntry | undefined =>
    (visualizer as unknown as { _visuals: Map<Entity, ClampEntry> })._visuals.get(entity);
  const signatureOf = (visualizer: EntityVisualizer, entity: Entity): string | null =>
    entryOf(visualizer, entity)?.clampSignature ?? null;
  const renderVersionOf = (visualizer: EntityVisualizer, entity: Entity): number | undefined =>
    entryOf(visualizer, entity)?.clampRenderVersion;
  const boundsOf = (visualizer: EntityVisualizer, entity: Entity): TerrainTileBounds | null | undefined =>
    entryOf(visualizer, entity)?.clampProbeBounds;

  /** 赤道上的短折线：三个顶点的经纬度都是精确值（atan2(0, x) = 0），包围盒恰为 [0, 0.4]° × {0}°。 */
  const EQUATOR_LINE = [onSphere(0, 0), onSphere(0.2, 0), onSphere(0.4, 0)];
  /** 地球另一头的一块（与上面几条线都不相交）。 */
  const FAR_AWAY: TerrainTileBounds = { west: -70, south: -31, east: -69, north: -30 };
  const clamped = (positions: Cartesian3[], sample: (lon: number, lat: number) => number): Entity =>
    new Entity({ polyline: { positions, heightReference: 'clampToGround', sampleHeight: sample } });

  it('变化范围与输入顶点包围盒不相交（地球另一头）→ 不重建，只把签名里的版本号换掉', () => {
    let version = 1;
    const changes = vi.fn((): TerrainTileBounds[] | null => [FAR_AWAY]);
    const entity = clamped(EQUATOR_LINE, () => 1500);
    const { visualizer, added, removed, live, writes } = setup([entity], undefined, () => version, changes);
    const first = onlyLive(live());
    visualizer.consumeChange(); // 清掉初始构建的脏标记

    visualizer.update(T0); // 首帧轮询：版本没变，不查变化范围
    expect(added).toHaveLength(1);
    expect(changes).not.toHaveBeenCalled();

    version = 2; // 渲染集变了，但进出的是地球另一头的瓦片
    visualizer.update(T1);
    expect(changes).toHaveBeenCalledTimes(1);
    expect(changes).toHaveBeenCalledWith(1); // 自上次建几何时的版本号起
    expect(added).toHaveLength(1);
    expect(removed).toHaveLength(0);
    expect(onlyLive(live())).toBe(first);
    expect(visualizer.consumeChange()).toBe(false); // 没重建 → 不置脏（按需渲染不出帧）
    expectHeights(vertexPositions(first, writes), () => 1500, '图元没动');
    expect(signatureOf(visualizer, entity)?.startsWith('2|')).toBe(true); // 签名里的版本号已更新
    expect(renderVersionOf(visualizer, entity)).toBe(2);

    version = 3; // 又一次无关变化：从 2 起（上一轮的版本号已被消化，不再因它触发）
    visualizer.update(LATER[0]);
    expect(changes).toHaveBeenLastCalledWith(2);
    expect(added).toHaveLength(1);
  });

  it('变化范围与包围盒相交（线中段正下方的一块）→ 重建一次；重建后版本稳定不再重建', () => {
    let version = 1;
    let changed: TerrainTileBounds[] = [];
    const entity = clamped(EQUATOR_LINE, () => 1500);
    const { visualizer, added, removed, live, writes } = setup(
      [entity],
      undefined,
      () => version,
      () => changed
    );
    const first = onlyLive(live());
    visualizer.update(T0);
    expect(added).toHaveLength(1);

    version = 2;
    changed = [{ west: 0.15, south: -0.05, east: 0.25, north: 0.05 }]; // 线中段正下方、跨赤道
    visualizer.update(T1);
    const second = onlyLive(live());
    expect(second).not.toBe(first);
    expect(removed).toEqual([first]);
    expect(added).toHaveLength(2);
    expect(visualizer.consumeChange()).toBe(true); // 重建置脏
    expectHeights(vertexPositions(second, writes), () => 1500, '重建后仍贴地');
    expect(renderVersionOf(visualizer, entity)).toBe(2); // 重建重录版本号
    expect(signatureOf(visualizer, entity)?.startsWith('2|')).toBe(true);

    for (const t of LATER) visualizer.update(t); // 版本稳定：不再重建
    expect(added).toHaveLength(2);
  });

  it('边界相触算相交（经度边、纬度边各验一次），差 1e-6° 才算不相交', () => {
    let version = 1;
    let changed: TerrainTileBounds[] = [];
    const { visualizer, added } = setup(
      [clamped(EQUATOR_LINE, () => 1500)],
      undefined,
      () => version,
      () => changed
    );
    visualizer.update(T0);
    expect(added).toHaveLength(1);

    // 包围盒西边界 = 经度 0：变化范围的东边界恰为 0 → 相触 → 重建
    version = 2;
    changed = [{ west: -1, south: -0.1, east: 0, north: 0.1 }];
    visualizer.update(T1);
    expect(added).toHaveLength(2);
    // 东边界差 1e-6° → 不相交 → 不重建（纬度方向是重叠的，只有经度在判）
    version = 3;
    changed = [{ west: -1, south: -0.1, east: -1e-6, north: 0.1 }];
    visualizer.update(LATER[0]);
    expect(added).toHaveLength(2);
    // 包围盒南 / 北边界 = 纬度 0：变化范围的北边界恰为 0 → 相触 → 重建
    version = 4;
    changed = [{ west: 0.1, south: -0.1, east: 0.2, north: 0 }];
    visualizer.update(LATER[1]);
    expect(added).toHaveLength(3);
    // 北边界差 1e-6° → 不相交 → 不重建
    version = 5;
    changed = [{ west: 0.1, south: -0.1, east: 0.2, north: -1e-6 }];
    visualizer.update(LATER[2]);
    expect(added).toHaveLength(3);
  });

  it('变化范围取不到（host 不提供 terrainRenderChanges / 它返回 null）→ 版本号一变就重建（只按版本号判定）', () => {
    for (const mode of ['absent', 'null'] as const) {
      let version = 1;
      const hostChanges = mode === 'null' ? (): TerrainTileBounds[] | null => null : undefined;
      const { visualizer, added } = setup(
        [clamped(EQUATOR_LINE, () => 1500)],
        undefined,
        () => version,
        hostChanges
      );
      visualizer.update(T0);
      expect(added, mode).toHaveLength(1);
      version = 2;
      visualizer.update(T1);
      expect(added, mode).toHaveLength(2); // 重建一次
      for (const t of LATER) visualizer.update(t);
      expect(added, mode).toHaveLength(2); // 重建重录签名后不再重建
    }
  });

  it('包围盒跨 ±180°：按最短经度弧包住（west > east），与同样跨 180° 的变化范围相交 → 重建；经度 0 处的变化不相交 → 不重建', () => {
    const DATE_LINE = [onSphere(-179.9, 0.5), onSphere(179.9, 0.5)];
    let version = 1;
    let changed: TerrainTileBounds[] = [];
    const entity = clamped(DATE_LINE, () => 1500);
    const { visualizer, added } = setup([entity], undefined, () => version, () => changed);
    const box = boundsOf(visualizer, entity);
    if (!box) throw new Error('贴地折线应有判定范围');
    expect(box.west, '反向包围盒：west > east').toBeGreaterThan(box.east);
    expect(box.west).toBeGreaterThan(179.8); // 从 179.9 …
    expect(box.east).toBeLessThan(-179.8); // … 向东绕过 180° 到 −179.9
    visualizer.update(T0);

    version = 2;
    changed = [{ west: -1, south: -1, east: 1, north: 1 }]; // 经度 0：不在最短弧上
    visualizer.update(T1);
    expect(added).toHaveLength(1); // 按朴素的 min/max（−179.9 → 179.9）包住会误判为相交
    version = 3;
    changed = [{ west: 175, south: -1, east: -175, north: 1 }]; // 变化范围自己也跨 180°
    visualizer.update(LATER[0]);
    expect(added).toHaveLength(2);
  });

  it('包围盒按贴地几何实际采样的球面弧外扩：70°N 的长段，弧中点鼓出到顶点纬度以北——那里的变化 → 重建；外扩之外的 → 不重建', () => {
    const HIGH_LINE = [onSphere(0, 70), onSphere(20, 70)];
    let version = 1;
    let changed: TerrainTileBounds[] = [];
    const entity = clamped(HIGH_LINE, () => 1500);
    const { visualizer, added } = setup([entity], undefined, () => version, () => changed);
    const box = boundsOf(visualizer, entity);
    if (!box) throw new Error('贴地折线应有判定范围');
    // 顶点的大地纬度约 70.12°，弧中点约 70.42°；外扩上界 asin(sin 70.12° / cos 6.8°) ≈ 71.3°
    expect(box.north).toBeGreaterThan(70.45);
    expect(box.north).toBeLessThan(71.6);
    visualizer.update(T0);

    version = 2;
    changed = [{ west: 9, south: 70.3, east: 11, north: 70.45 }]; // 顶点纬度之外、弧中点之上
    visualizer.update(T1);
    expect(added).toHaveLength(2);
    version = 3;
    changed = [{ west: 9, south: 72, east: 11, north: 73 }]; // 外扩上界之外
    visualizer.update(LATER[0]);
    expect(added).toHaveLength(2);
  });

  it('同一次轮询里高程签名也变了（地形后到）：即使变化范围不相交也重建，不被「只换版本号」吞掉', () => {
    let terrain = 0;
    let version = 1;
    const entity = clamped(EQUATOR_LINE, () => terrain);
    const { visualizer, added, removed, live, writes } = setup(
      [entity], undefined, () => version, () => [FAR_AWAY]
    );
    const first = onlyLive(live());
    expectHeights(vertexPositions(first, writes), () => 0, '地形未到');
    visualizer.update(T0);

    terrain = 1500;
    version = 2;
    visualizer.update(T1);
    const second = onlyLive(live());
    expect(second).not.toBe(first);
    expect(removed).toEqual([first]);
    expect(added).toHaveLength(2);
    expectHeights(vertexPositions(second, writes), () => 1500, '地形到后');
    expect(renderVersionOf(visualizer, entity)).toBe(2);
  });

  it('多边形同样按范围判定：地球另一头的变化不重建，压在面下的一块重建', () => {
    let version = 1;
    let changed: TerrainTileBounds[] = [FAR_AWAY];
    const entity = new Entity({
      polygon: { hierarchy: { positions: RING }, heightReference: 'clampToGround', sampleHeight: () => 800 },
    });
    const { visualizer, added, live, writes } = setup([entity], undefined, () => version, () => changed);
    const box = boundsOf(visualizer, entity);
    if (!box) throw new Error('贴地多边形应有判定范围');
    expect(box.west).toBeLessThan(109.95); // 包住外环（110 ± 0.1，大地纬度约 30.07–30.27）
    expect(box.east).toBeGreaterThan(110.05);
    expect(box.south).toBeLessThan(30.1);
    expect(box.north).toBeGreaterThan(30.2);
    visualizer.update(T0);

    version = 2;
    visualizer.update(T1);
    expect(added).toHaveLength(1);

    version = 3;
    changed = [{ west: 110.05, south: 30.05, east: 110.15, north: 30.15 }];
    visualizer.update(LATER[0]);
    expect(added).toHaveLength(2);
    expectHeights(vertexPositions(polygonOf(live()), writes), () => 800, '重建后仍贴地');
  });

  it('非贴地实体：没有判定范围，版本号怎么变都不重建、也不查变化范围', () => {
    const plain = new Entity({ polyline: { positions: SHORT_LINE } });
    let version = 1;
    const changes = vi.fn((): TerrainTileBounds[] | null => [{ west: -180, south: -90, east: 180, north: 90 }]);
    const { visualizer, added } = setup([plain], undefined, () => version, changes);
    expect(boundsOf(visualizer, plain)).toBeNull();
    version = 2;
    for (const t of [T0, T1, ...LATER]) visualizer.update(t);
    expect(added).toHaveLength(1);
    expect(changes).not.toHaveBeenCalled();
  });
});
