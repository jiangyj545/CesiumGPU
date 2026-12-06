/**
 * clampOverTerrainEntity.spec.ts – 实体贴地多边形走引擎缺省的起伏细分（第六轮 F 清单包 B，2026-12-06）。
 *
 * 背景：贴地多边形「65% 面积深度冲突」的根因在几何层（探针阈值 3 米 > 深度偏置 1.5 米、下限 150 米
 * ≥ 地形网格格距、细分深度优先），修复在 PolygonGeometry 的缺省值与细分顺序里（见
 * tests/geometry/clampOverTerrainRefinement.spec.ts）。EntityVisualizer 不覆盖这些缺省值，
 * 实体图元理应直接受益——本 spec 钉住这条链路：
 *   ① `entity.polygon.heightReference = 'clampToGround'` 建出的图元，顶点 / 索引与直接按缺省
 *      调用 `PolygonGeometry` 的结果相同（采样器 = 图形自带的 `sampleHeight`），并开了
 *      `groundDepthBias`；
 *   ② 起伏采样器下，图元网格（从桩 Context 的 writeBuffer 快照回读）内部采样点的落后 ≤ 深度偏置
 *      1.5 米——与几何 spec 同一判据，换到实体链路上再钉一次；
 *   ③ 非贴地实体多边形不受影响：采样器不被调用、图元只有环顶点；
 *   ④ 折线照旧：贴地折线图元开 groundDepthBias、顶点贴在采样高程上。
 *
 * 建几何的墙钟时间上限按 `performance.now()` 计：这里把它钉成常数（时间闸永不触发），结果不随
 * 机器负载波动。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import type { Primitive } from '../../src/scene/Primitive';
import type { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity } from '../../src/dataSource/Entity';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { PolygonGeometry } from '../../src/geometry/PolygonGeometry';
import { GROUND_DEPTH_BIAS_MIN_METRES } from '../../src/scene/groundDepthBias';

const EARTH = 6378137.0;
const E2 = 1 - (6356752.3142 / 6378137) ** 2;
const STRIDE = 8; // [px, py, pz, nx, ny, nz, u, v]

// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，stub 即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

afterEach(() => {
  vi.restoreAllMocks();
});

// ── 夹具 ─────────────────────────────────────────────────────────────────────

function onUnitSphere(lonDeg: number, latDeg: number): Cartesian3 {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  const cosLat = Math.cos(lat);
  return new Cartesian3(cosLat * Math.cos(lon), cosLat * Math.sin(lon), Math.sin(lat));
}

/** 环中心（地心 110° / 30°）的大地经纬度——采样器收到的是大地经纬度（比地心纬度高约 0.17°）。 */
const CENTER = (() => {
  const p = onUnitSphere(110, 30);
  return [
    Math.atan2(p.y, p.x) * 180 / Math.PI,
    Math.atan2(p.z / (1 - E2), Math.hypot(p.x, p.y)) * 180 / Math.PI,
  ] as const;
})();
const M_PER_DEG_LON = (Math.PI / 180) * EARTH * Math.cos((30 * Math.PI) / 180);
const M_PER_DEG_LAT = 110968;

/** 圆顶地形：主穹顶振幅 300 米、σ = 500 米 + 5% 倾斜（同 tests/geometry/clampOverTerrainRefinement.spec.ts）。 */
function domes(lon: number, lat: number): number {
  const x = (lon - CENTER[0]) * M_PER_DEG_LON;
  const y = (lat - CENTER[1]) * M_PER_DEG_LAT;
  return 200 + 0.05 * x + 300 * Math.exp(-(x * x + y * y) / (2 * 500 * 500));
}

/** 约 4.3 × 4.5 公里的方环（边 0.04°），穹顶在面里。 */
const RING = [
  onUnitSphere(109.98, 29.98), onUnitSphere(110.02, 29.98),
  onUnitSphere(110.02, 30.02), onUnitSphere(109.98, 30.02),
];

function lonLatOf(p: Cartesian3): [number, number] {
  return [
    Math.atan2(p.y, p.x) * 180 / Math.PI,
    Math.atan2(p.z / (1 - E2), Math.hypot(p.x, p.y)) * 180 / Math.PI,
  ];
}

/** 贴地点的径向高（米）= 采样器返回的高程（与 `Measure.clampToTerrain` 同口径）。 */
function heightMetres(p: Cartesian3): number {
  const lat = (lonLatOf(p)[1] * Math.PI) / 180;
  const sinLat = Math.sin(lat);
  const n = 1 / Math.sqrt(1 - E2 * sinLat * sinLat);
  const surfaceRadius = n * Math.sqrt(1 - E2 * (2 - E2) * sinLat * sinLat);
  return (Cartesian3.magnitude(p) / surfaceRadius - 1) * EARTH;
}

// ── 记录型桩 ─────────────────────────────────────────────────────────────────

type Writes = Map<object, Float32Array | Uint32Array>;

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
      writes.set(buffer, data.slice());
    },
    createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
  return { context, writes };
}

interface Harness {
  live: () => Primitive[];
  writes: Writes;
}

/** 建集合 + 可视化器并挂上实体（构造即建几何）。host 不给缺省采样器（用图形自带的）。 */
function setup(entities: Entity[]): Harness {
  const collection = new EntityCollection();
  for (const entity of entities) collection.add(entity);
  const { context, writes } = stubContext();
  const added: Primitive[] = [];
  const removed: Primitive[] = [];
  const host: EntityVisualizerHost = {
    primitives: { remove: (p: Primitive) => { removed.push(p); } } as unknown as PrimitiveCollection,
    addPrimitive: (p) => added.push(p),
    addTransparentPrimitive: (p) => added.push(p),
    camera: { position: new Cartesian3(2, 0, 0), frustum: { fov: 1 } },
    viewportHeightPx: 800,
  };
  new EntityVisualizer(context, collection, host);
  return { live: () => added.filter((p) => !removed.includes(p)), writes };
}

function written<T extends Float32Array | Uint32Array>(writes: Writes, primitive: Primitive, field: string): T {
  const buffer = (primitive as unknown as Record<string, object>)[field];
  const write = writes.get(buffer);
  if (!write) throw new Error(`图元的 ${field} 数据未下发（桩 Context 没记到 writeBuffer）`);
  return write as T;
}

function meshOf(primitive: Primitive, writes: Writes): { pos: Cartesian3[]; indices: Uint32Array } {
  const v = written<Float32Array>(writes, primitive, '_vertexBuffer');
  const indices = written<Uint32Array>(writes, primitive, '_indexBuffer');
  const pos: Cartesian3[] = [];
  for (let o = 0; o + 2 < v.length; o += STRIDE) pos.push(new Cartesian3(v[o], v[o + 1], v[o + 2]));
  return { pos, indices };
}

/**
 * 平面片落后地形的最大值（米）：每个三角形内部重心网格点（步长 1/4）处，采样高程 − 平面片
 * 高度（顶点径向高的线性插值）。与 tests/geometry/clampOverTerrainRefinement.spec.ts 同判据。
 */
function maxProtrusionMetres(mesh: { pos: Cartesian3[]; indices: Uint32Array }, sampler: (lon: number, lat: number) => number): number {
  let worst = -Infinity;
  const { pos, indices } = mesh;
  for (let t = 0; t + 2 < indices.length; t += 3) {
    const a = pos[indices[t]], b = pos[indices[t + 1]], c = pos[indices[t + 2]];
    const ha = heightMetres(a), hb = heightMetres(b), hc = heightMetres(c);
    for (let i = 1; i <= 3; i++) {
      for (let j = 1; j <= 4 - i; j++) {
        const la = i / 4, lb = j / 4, lc = 1 - la - lb;
        const p = Cartesian3.normalize(
          new Cartesian3(la * a.x + lb * b.x + lc * c.x, la * a.y + lb * b.y + lc * c.y, la * a.z + lb * b.z + lc * c.z),
          new Cartesian3(),
        );
        const [lon, lat] = lonLatOf(p);
        worst = Math.max(worst, sampler(lon, lat) - (la * ha + lb * hb + lc * hc));
      }
    }
  }
  return worst;
}

/** 时间闸钉死：performance.now() 恒为 0 → 建几何的墙钟预算永不触发。 */
function freezeClock(): void {
  vi.spyOn(performance, 'now').mockReturnValue(0);
}

// ── 用例 ─────────────────────────────────────────────────────────────────────

describe('实体贴地多边形：走引擎缺省的起伏细分', () => {
  it('① 图元的顶点 / 索引与直接按缺省调用 PolygonGeometry 相同，且开 groundDepthBias', () => {
    freezeClock();
    const entity = new Entity({
      polygon: { hierarchy: { positions: RING }, heightReference: 'clampToGround', sampleHeight: domes },
    });
    const { live, writes } = setup([entity]);
    const primitive = live()[0];
    expect(primitive, '场上应有贴地多边形图元').toBeDefined();
    expect(primitive.translucent, 'alpha 1 → 不透明').toBe(false);
    expect(primitive.groundDepthBias, '贴地图元应开深度偏置').toBe(true);

    const direct = PolygonGeometry.fromCartesianPositions(RING, { heightReference: 'clampToGround', sampleHeight: domes });
    const mesh = meshOf(primitive, writes);
    expect(mesh.pos.length).toBe(direct.vertexCount);
    expect(Array.from(mesh.indices)).toEqual(Array.from(direct.indices));
    // 不只是最长边细分：穹顶处确实按起伏加密了。
    const base = PolygonGeometry.fromCartesianPositions(RING, { heightReference: 'clampToGround', sampleHeight: () => 1000 });
    expect(mesh.indices.length).toBeGreaterThan(base.indexCount * 20);
  });

  it('② 起伏采样器下，图元网格内部采样点落后地形的最大值 ≤ 深度偏置 1.5 米', () => {
    freezeClock();
    const { live, writes } = setup([
      new Entity({
        polygon: { hierarchy: { positions: RING }, heightReference: 'clampToGround', sampleHeight: domes },
      }),
    ]);
    const mesh = meshOf(live()[0], writes);
    expect(maxProtrusionMetres(mesh, domes)).toBeLessThanOrEqual(GROUND_DEPTH_BIAS_MIN_METRES);
  });

  it('③ 非贴地实体多边形不受影响：采样器不被调用，图元只有环顶点', () => {
    freezeClock();
    const sampler = vi.fn(domes);
    const { live, writes } = setup([
      new Entity({ polygon: { hierarchy: { positions: RING }, sampleHeight: sampler } }),
    ]);
    expect(sampler).not.toHaveBeenCalled();
    expect(meshOf(live()[0], writes).pos.length).toBe(RING.length);
    expect(live()[0].groundDepthBias, '非贴地多边形不开深度偏置').toBe(false);
  });

  it('④ 贴地折线照旧：开 groundDepthBias，中心线顶点贴在采样高程上', () => {
    freezeClock();
    const line = [onUnitSphere(109.99, 29.99), onUnitSphere(110.01, 30.01)];
    const { live, writes } = setup([
      new Entity({ polyline: { positions: line, width: 2, heightReference: 'clampToGround', sampleHeight: domes } }),
    ]);
    const primitive = live()[0];
    expect(primitive.translucent, '折线恒 translucent').toBe(true);
    expect(primitive.groundDepthBias).toBe(true);
    const mesh = meshOf(primitive, writes);
    const segments = Math.floor(mesh.pos.length / 4);
    expect(segments).toBeGreaterThan(30); // 均匀细分（每段 ≥ 32 份）仍在
    for (let i = 0; i < mesh.pos.length; i += 4) {
      const [lon, lat] = lonLatOf(mesh.pos[i]);
      expect(Math.abs(heightMetres(mesh.pos[i]) - domes(lon, lat)), `中心线顶点 ${i / 4} 的高程`).toBeLessThan(1);
    }
  });
});
