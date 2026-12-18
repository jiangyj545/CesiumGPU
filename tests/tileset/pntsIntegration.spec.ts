/**
 * pntsIntegration.spec.ts – pnts 点云集成：
 * ① `buildPointCloudRecords`（瓦片局部米 → 归一化 ECEF → 相对瓦片包围球中心的 f32 米 + rgba8 打包）；
 * ② `PointCloudBatch` / `PointCloudCollection`（校验 / show / 销毁幂等）；
 * ③ `PointCloudPass`（空集合零命令、深度只读挂载、管线状态、show + 视锥剔除、动态偏移绘制）；
 * ④ Tileset3D 端到端（pnts 不再被拦截计 failed；批次随渲染集 show / 隐藏；驱逐移除并销毁）。
 *
 * 全部合成数据（手拼 pnts 字节；假 device / encoder 记录型桩，范式照 tests/scene/backgroundColor.spec）。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { parsePnts } from '../../src/tileset/PntsDecoder';
import { buildPointCloudRecords } from '../../src/tileset/TilesetPrimitive';
import { Tileset3D } from '../../src/tileset/Tileset3D';
import {
  PointCloudBatch,
  PointCloudCollection,
  POINT_CLOUD_EARTH_RADIUS,
} from '../../src/scene/PointCloudCollection';
import { PointCloudPass, POINT_CLOUD_PARAMS_STRIDE } from '../../src/scene/passes/PointCloudPass';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import type { Scene } from '../../src/scene/Scene';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import type { Context } from '../../src/renderer/Context';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';

// node 环境无 WebGPU 全局枚举 —— 桩范式照 tests/scene/backgroundColor.spec.ts
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= {
  TEXTURE_BINDING: 0x08, COPY_DST: 0x04, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x02,
};
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= {
  MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40,
  COPY_DST: 0x08, COPY_SRC: 0x04, STORAGE: 0x80,
};

const R = POINT_CLOUD_EARTH_RADIUS;

// ── 合成 pnts ────────────────────────────────────────────────────────────────

function pad8(n: number): number {
  return (8 - (n % 8)) % 8;
}

interface PntsParts {
  featureTableJson: object;
  featureTableBin?: Uint8Array;
}

/** 规范 pnts：28B 头 + 空格补齐 8 的 JSON + 二进表（8 字节对齐）。 */
function buildPnts(parts: PntsParts): ArrayBuffer {
  const jsonRaw = new TextEncoder().encode(JSON.stringify(parts.featureTableJson));
  const jsonLen = jsonRaw.length + pad8(28 + jsonRaw.length);
  const bin = parts.featureTableBin ?? new Uint8Array(0);
  const binLen = bin.length + pad8(bin.length);
  const total = 28 + jsonLen + binLen;
  const out = new ArrayBuffer(total);
  const dv = new DataView(out);
  const u8 = new Uint8Array(out);
  dv.setUint32(0, 0x73746e70, true); // 'pnts'
  dv.setUint32(4, 1, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, jsonLen, true);
  dv.setUint32(16, binLen, true);
  dv.setUint32(20, 0, true);
  dv.setUint32(24, 0, true);
  u8.set(jsonRaw, 28);
  u8.fill(0x20, 28 + jsonRaw.length, 28 + jsonLen);
  u8.set(bin, 28 + jsonLen);
  return out;
}

/** 2 点：局部 (0,0,10) 红不透、 (100,0,10) 绿半透（Z-up 瓦片局部米）。 */
function buildTwoPointPnts(): ArrayBuffer {
  const bin = new Uint8Array(24 + 8);
  new Float32Array(bin.buffer, 0, 6).set([0, 0, 10, 100, 0, 10]);
  new Uint8Array(bin.buffer, 24, 8).set([255, 0, 0, 255, 0, 255, 0, 128]);
  return buildPnts({
    featureTableJson: {
      POINTS_LENGTH: 2,
      POSITION: { byteOffset: 0 },
      RGBA: { byteOffset: 24 },
    },
    featureTableBin: bin,
  });
}

/** 瓦片变换：平移 (R,0,0) 后整体 /R（N = S·T；赤道本初子午线交点，局部 Z 向上）。 */
function tileTransformAtEquator(): Matrix4 {
  return Matrix4.multiply(
    Matrix4.fromUniformScale(1 / R),
    Matrix4.fromTranslation(new Cartesian3(R, 0, 0)),
    new Matrix4(),
  );
}

function makeRecords(count = 2): {
  positions: Float32Array;
  colors: Uint32Array;
  center: { x: number; y: number; z: number };
  radiusMeters: number;
} {
  const positions = new Float32Array(count * 3);
  const colors = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = i * 10;
    positions[i * 3 + 2] = 5;
    colors[i] = 0xff0000ff;
  }
  return { positions, colors, center: { x: 1, y: 0, z: 0 }, radiusMeters: 100 };
}

// ── ① buildPointCloudRecords ─────────────────────────────────────────────────

describe('buildPointCloudRecords – 局部米 → 归一化 ECEF → 相对瓦片包围球中心 f32 米', () => {
  it('以瓦片包围球中心为基准：相对偏移 = (world − center) × R（米）；颜色 rgba8 打包', () => {
    const tile = parsePnts(buildTwoPointPnts());
    const N = tileTransformAtEquator();
    // 瓦片局部原点（包围球中心）经 N 映射 = 平移列（f32；与调度层 transformSphere 同一算式）
    const center = new Cartesian3(N.values[12], N.values[13], N.values[14]);
    const records = buildPointCloudRecords(tile, N, {
      sphere: { center, radius: 0.001 },
      geometricError: 50,
    });
    // 点 0 世界 = (1, 0, 10/R) → 相对 (1,0,0) = (0, 0, 10) 米
    expect(records.center.x).toBe(center.x);
    expect(records.positions[0]).toBeCloseTo(0, 4);
    expect(records.positions[1]).toBeCloseTo(0, 4);
    expect(records.positions[2]).toBeCloseTo(10, 3);
    // 点 1 = (1 + 100/R, 0, 10/R) → 相对 (100, 0, 10) 米（纯平移变换：局部 x 即 ECEF x）
    expect(records.positions[3]).toBeCloseTo(100, 3);
    expect(records.positions[4]).toBeCloseTo(0, 4);
    expect(records.positions[5]).toBeCloseTo(10, 3);
    // 半径取 max(实际最大距离 ≈ 100.5m, 瓦片包围球半径 0.001×R = 6378.137m)
    expect(records.radiusMeters).toBeCloseTo(0.001 * R, 3);
    // 颜色：红不透 / 绿半透
    expect(records.colors[0]).toBe(0xff0000ff);
    expect(records.colors[1]).toBe(0x8000ff00);
  });

  it('无 tile 时以点云质心为中心；半径为到质心的最大距离', () => {
    const tile = parsePnts(buildTwoPointPnts());
    const N = tileTransformAtEquator();
    const records = buildPointCloudRecords(tile, N);
    // 质心 x = 平移列 + 50/R（两点 x 向相距 100 m）→ 两点相对质心 ±50 米（x 向）
    expect(records.center.x).toBeCloseTo(N.values[12] + 50 / R, 9);
    expect(records.positions[0]).toBeCloseTo(-50, 3);
    expect(records.positions[3]).toBeCloseTo(50, 3);
    expect(records.positions[2]).toBeCloseTo(0, 3);
    expect(records.radiusMeters).toBeCloseTo(50, 2);
  });

  it('RTC = 绝对 ECEF + 点间距 1 cm：优先局部坐标 localPositions，RTC 在 f64 里加回 → 1 cm 细节保留', () => {
    // 局部两点 (0,0,10) / (0.01,0,10)，RTC_CENTER = 绝对 ECEF (R,0,0)
    const bin = new Uint8Array(24 + 8);
    new Float32Array(bin.buffer, 0, 6).set([0, 0, 10, 0.01, 0, 10]);
    new Uint8Array(bin.buffer, 24, 8).set([255, 0, 0, 255, 0, 255, 0, 255]);
    const pnts = buildPnts({
      featureTableJson: {
        POINTS_LENGTH: 2,
        POSITION: { byteOffset: 0 },
        RGBA: { byteOffset: 24 },
        RTC_CENTER: [R, 0, 0],
      },
      featureTableBin: bin,
    });
    const tile = parsePnts(pnts);
    // 解码器契约：localPositions 不含 RTC；positions = local + RTC（f32 折叠 → 两点重合）
    expect(Array.from(tile.localPositions.slice(0, 6))).toEqual([0, 0, 10, Math.fround(0.01), 0, 10]);
    expect(tile.positions[3]).toBe(tile.positions[0]); // f32(R + 0.01) = R
    // 恒等缩放（1/R）transform：world = (local + RTC) / R；无 tile → 质心为中心
    const records = buildPointCloudRecords(tile, Matrix4.fromUniformScale(1 / R));
    // 两点相对质心 x = ±0.005 m（1 cm 间距保留；若误用已含 RTC 的 positions，f32 折叠后两点重合 → 0）
    expect(records.positions[0]).toBeCloseTo(-0.005, 6);
    expect(records.positions[3]).toBeCloseTo(0.005, 6);
    // y 相对质心 = 0；z 两点同高 → 0
    expect(records.positions[1]).toBeCloseTo(0, 6);
    expect(records.positions[4]).toBeCloseTo(0, 6);
    expect(records.positions[2]).toBeCloseTo(0, 6);
    expect(records.positions[5]).toBeCloseTo(0, 6);
    // 质心：x = m[0]·(R + 0.005)，z = m[10]·10（m 为 f32(1/R) 对角阵 → 相对量按 f32 系数比）
    const m = Matrix4.fromUniformScale(1 / R).values;
    expect(records.center.x / (m[0] * R)).toBeCloseTo(1 + 0.005 / R, 12);
    expect(records.center.z * R).toBeCloseTo(10, 4);
  });
});

// ── ② PointCloudBatch / PointCloudCollection ─────────────────────────────────

describe('PointCloudBatch / PointCloudCollection', () => {
  it('构造校验：颜色长度不符 / 位置非有限 → RangeError；半径按归一化单位存', () => {
    const base = makeRecords(2);
    expect(() => new PointCloudBatch({} as Context, { ...base, colors: new Uint32Array(1) }))
      .toThrow(RangeError);
    const badPos = new Float32Array([0, 0, 0, 1, Number.NaN, 0]);
    expect(() => new PointCloudBatch({} as Context, { ...base, positions: badPos })).toThrow(RangeError);
    const batch = new PointCloudBatch({} as Context, base);
    expect(batch.pointCount).toBe(2);
    expect(batch.radius).toBeCloseTo(100 / R, 12);
    expect(batch.show).toBe(true);
    expect(batch.pointSizePx).toBe(2);
    expect(batch.attenuation).toBe(false);
  });

  it('集合：add / remove（不销毁）/ destroy 全部批次且幂等；批次 destroy 幂等', () => {
    const collection = new PointCloudCollection();
    const a = new PointCloudBatch({} as Context, makeRecords());
    const b = new PointCloudBatch({} as Context, makeRecords());
    collection.add(a);
    collection.add(b);
    collection.add(a); // 幂等
    expect(collection.size).toBe(2);
    expect(collection.list[0]).toBe(a);
    expect(collection.remove(a)).toBe(true);
    expect(collection.remove(a)).toBe(false);
    expect(a.destroyed).toBe(false); // remove 不销毁
    collection.destroy();
    expect(collection.size).toBe(0);
    expect(b.destroyed).toBe(true);
    a.destroy();
    a.destroy(); // 幂等
    expect(a.destroyed).toBe(true);
  });
});

// ── ③ PointCloudPass（记录型假 device）────────────────────────────────────────

class FakeBuffer {
  label: string | undefined;
  size: number;
  destroyed = false;
  constructor(desc: { label?: string; size: number }) {
    this.label = desc.label;
    this.size = desc.size;
  }
  destroy(): void { this.destroyed = true; }
}

interface PassHarness {
  context: Context;
  encoder: GPUCommandEncoder;
  scenePasses: Array<{
    label: string;
    color: Array<{ view: unknown; loadOp: string; storeOp: string }>;
    depth: { view: unknown; readOnly: boolean } | null;
    pipeline: unknown;
    bindGroups: Array<{ index: number; group: unknown; offsets?: number[] }>;
    vertexBuffers: Array<{ slot: number; buffer: unknown }>;
    indexBuffer: unknown;
    draws: Array<[number, number]>;
  }>;
  pipelines: Array<{ label?: string; desc: GPURenderPipelineDescriptor }>;
  buffers: FakeBuffer[];
  depthView: GPUTextureView;
}

function makePassHarness(): PassHarness {
  const depthView = { label: 'fake-depth-view' } as unknown as GPUTextureView;
  const pipelines: PassHarness['pipelines'] = [];
  const buffers: FakeBuffer[] = [];
  const scenePasses: PassHarness['scenePasses'] = [];
  const device = {
    createBuffer: (desc: { label?: string; size: number }) => {
      const b = new FakeBuffer(desc);
      buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createShaderModule: (desc: { label?: string }) => ({ label: desc.label }),
    createBindGroupLayout: (desc: { label?: string }) => ({ label: desc.label }),
    createPipelineLayout: (desc: { label?: string }) => ({ label: desc.label }),
    createBindGroup: (desc: { label?: string }) => ({ label: desc.label }),
    createRenderPipeline: (desc: GPURenderPipelineDescriptor) => {
      pipelines.push({ label: desc.label, desc });
      return { label: desc.label } as unknown as GPURenderPipeline;
    },
    queue: { writeBuffer: vi.fn(), submit: vi.fn() },
  };
  let currentPass: PassHarness['scenePasses'][number] | null = null;
  const encoder = {
    beginRenderPass: (desc: GPURenderPassDescriptor & { label?: string }) => {
      const rec = {
        label: desc.label ?? '',
        color: (desc.colorAttachments as GPUColorAttachment[]).map((c) => ({
          view: c.view, loadOp: c.loadOp, storeOp: c.storeOp,
        })),
        depth: desc.depthStencilAttachment
          ? {
              view: desc.depthStencilAttachment.depthReadOnly ? desc.depthStencilAttachment.view : null,
              readOnly: desc.depthStencilAttachment.depthReadOnly === true,
            }
          : null,
        pipeline: null,
        bindGroups: [],
        vertexBuffers: [],
        indexBuffer: null,
        draws: [],
      } as PassHarness['scenePasses'][number];
      scenePasses.push(rec);
      currentPass = rec;
      return {
        setPipeline: (p: unknown) => { rec.pipeline = p; },
        setBindGroup: (index: number, group: unknown, offsets?: number[]) => {
          rec.bindGroups.push({ index, group, offsets });
        },
        setVertexBuffer: (slot: number, buffer: unknown) => { rec.vertexBuffers.push({ slot, buffer }); },
        setIndexBuffer: (buffer: unknown) => { rec.indexBuffer = buffer; },
        drawIndexed: (indexCount: number, instanceCount: number) => {
          rec.draws.push([indexCount, instanceCount]);
        },
        end: () => { currentPass = null; },
      };
    },
  } as unknown as GPUCommandEncoder;
  const context = {
    device,
    deviceLost: false,
    writeBuffer: vi.fn(),
  } as unknown as Context;
  return { context, encoder, scenePasses, pipelines, buffers, depthView };
}

function makeGbuffer(depthView: GPUTextureView): GBufferPass {
  return { getDepthView: () => depthView } as unknown as GBufferPass;
}

/** 俯视 (1,0,0)（原点正上方 nadir）的相机：位置模长 2。 */
function makeNadirCamera(): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: 0, lat: 0, height: R }, // 归一化 |p| = 2
    orientation: { heading: 0, pitch: -Math.PI / 2 },
  });
  return camera;
}

describe('PointCloudPass – 空集合 / 深度只读 / 剔除 / 绘制', () => {
  it('空集合：execute 零 render pass、不建任何管线 / 缓冲；debugStats 全零', () => {
    const h = makePassHarness();
    const gbuffer = makeGbuffer(h.depthView);
    const collection = new PointCloudCollection();
    const cameraBuffer = new FakeBuffer({ label: 'cam', size: 336 }) as unknown as GPUBuffer;
    const pass = new PointCloudPass(h.context, gbuffer, cameraBuffer, collection, 'bgra8unorm');
    pass.updateCamera(makeNadirCamera());
    expect(pass.debugStats()).toEqual({ visibleBatches: 0, visiblePoints: 0 });
    pass.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.scenePasses.length).toBe(0);
    expect(h.pipelines.length).toBe(0);
    expect(h.buffers.length).toBe(0);
    pass.destroy(); // 没建资源也安全
  });

  it('可见批次：只读挂 G-Buffer 深度 + 颜色 load/store + 管线状态（depthWriteEnabled false / less-equal / src-alpha）+ 动态偏移', () => {
    const h = makePassHarness();
    const gbuffer = makeGbuffer(h.depthView);
    const collection = new PointCloudCollection();
    const batch = collection.add(new PointCloudBatch(h.context, makeRecords(3)));
    const cameraBuffer = new FakeBuffer({ label: 'cam', size: 336 }) as unknown as GPUBuffer;
    const pass = new PointCloudPass(h.context, gbuffer, cameraBuffer, collection, 'bgra8unorm');
    pass.updateCamera(makeNadirCamera());

    const target = { label: 'target' } as unknown as GPUTextureView;
    pass.execute(h.encoder, target, 0);

    expect(h.scenePasses.length).toBe(1);
    const rec = h.scenePasses[0];
    expect(rec.label).toBe('Point Cloud Pass');
    expect(rec.color).toHaveLength(1);
    expect(rec.color[0].view).toBe(target);
    expect(rec.color[0].loadOp).toBe('load');
    expect(rec.color[0].storeOp).toBe('store');
    expect(rec.depth?.view).toBe(h.depthView);
    expect(rec.depth?.readOnly).toBe(true);

    // 管线：深度只读不写 + less-equal + alpha 混合
    expect(h.pipelines.length).toBe(1);
    const desc = h.pipelines[0].desc;
    expect(desc.depthStencil).toMatchObject({
      format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal',
    });
    const targetState = (desc.fragment!.targets as GPUColorTargetState[])[0];
    expect(targetState.format).toBe('bgra8unorm');
    expect(targetState.blend).toEqual({
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    });

    // 绘制：1 个批次 → drawIndexed(6, pointCount)；组 1 动态偏移 0；实例缓冲在 slot 1
    expect(rec.draws).toEqual([[6, 3]]);
    expect(rec.bindGroups.map((b) => b.index).sort()).toEqual([0, 1, 2]);
    const g1 = rec.bindGroups.find((b) => b.index === 1)!;
    expect(g1.offsets).toEqual([0]);
    expect(rec.vertexBuffers.map((v) => v.slot)).toEqual([0, 1]);
    expect(batch.pointCount).toBe(3);

    // 同一帧第二次 execute：管线复用（不重复创建），批次参数走动态偏移
    const batch2 = collection.add(new PointCloudBatch(h.context, makeRecords(2)));
    pass.execute(h.encoder, target, 0);
    expect(h.pipelines.length).toBe(1);
    expect(h.scenePasses.length).toBe(2);
    expect(h.scenePasses[1].draws).toEqual([[6, 3], [6, 2]]);
    expect(h.scenePasses[1].bindGroups.filter((b) => b.index === 1).map((b) => b.offsets))
      .toEqual([[0], [POINT_CLOUD_PARAMS_STRIDE]]);
    expect(batch2.pointCount).toBe(2);
  });

  it('show=false 与视锥外批次不绘制；debugStats 与 execute 用同一套可见性', () => {
    const h = makePassHarness();
    const gbuffer = makeGbuffer(h.depthView);
    const collection = new PointCloudCollection();
    const visible = collection.add(new PointCloudBatch(h.context, makeRecords(3)));
    const hidden = collection.add(new PointCloudBatch(h.context, makeRecords(4)));
    const behind = collection.add(new PointCloudBatch(h.context, {
      ...makeRecords(5),
      center: { x: -1, y: 0, z: 0 }, // 地球背面（俯视原点相机的视锥外）
    }));
    hidden.show = false;
    const pass = new PointCloudPass(
      h.context, gbuffer, new FakeBuffer({ label: 'cam', size: 336 }) as unknown as GPUBuffer,
      collection, 'bgra8unorm',
    );
    pass.updateCamera(makeNadirCamera());
    expect(pass.debugStats()).toEqual({ visibleBatches: 1, visiblePoints: 3 });
    pass.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.scenePasses.length).toBe(1);
    expect(h.scenePasses[0].draws).toEqual([[6, 3]]);
    expect(visible.show).toBe(true);
    expect(behind.show).toBe(true);
  });

  it('setTargetFormat 切格式 → 新管线；setToneMapped(HDR 线性) → 新管线；destroy 后 execute 零命令', () => {
    const h = makePassHarness();
    const gbuffer = makeGbuffer(h.depthView);
    const collection = new PointCloudCollection();
    collection.add(new PointCloudBatch(h.context, makeRecords(1)));
    const pass = new PointCloudPass(
      h.context, gbuffer, new FakeBuffer({ label: 'cam', size: 336 }) as unknown as GPUBuffer,
      collection, 'bgra8unorm',
    );
    pass.updateCamera(makeNadirCamera());
    pass.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.pipelines.length).toBe(1);
    expect(h.pipelines[0].desc.fragment!.targets as GPUColorTargetState[]).toHaveLength(1);

    pass.setTargetFormat('rgba16float'); // 线性目标 + 缺省 toneMapped=true → 线性输出标志 1
    pass.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.pipelines.length).toBe(2);
    expect((h.pipelines[1].desc.fragment!.targets as GPUColorTargetState[])[0].format).toBe('rgba16float');

    pass.setToneMapped(false);
    pass.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.pipelines.length).toBe(3);

    pass.destroy();
    const passesBefore = h.scenePasses.length;
    pass.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.scenePasses.length).toBe(passesBefore);
    pass.destroy(); // 幂等
  });
});

// ── ④ Tileset3D 端到端 ───────────────────────────────────────────────────────

function stubTilesetFetch(payload: object): void {
  vi.stubGlobal('fetch', vi.fn(async () => ({
    ok: true,
    arrayBuffer: async () =>
      new TextEncoder().encode(JSON.stringify(payload)).buffer as ArrayBuffer,
  })));
}

function makeNadirCameraForTileset(): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: 0, lat: 0, height: Camera.EARTH_SCALE },
    orientation: { heading: 0, pitch: -Math.PI / 2 },
  });
  return camera;
}

async function settle(): Promise<void> {
  for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0));
}

/** 假 scene：真实 PrimitiveCollection + 真实 PointCloudCollection（可选记录）。 */
function makeFakeScene(): {
  scene: Scene;
  collection: PrimitiveCollection;
  pointClouds: PointCloudCollection;
} {
  const collection = new PrimitiveCollection();
  const pointClouds = new PointCloudCollection();
  const scene = {
    primitives: collection,
    pointClouds,
    addPrimitive: (p: Primitive) => { collection.add(p); },
    addTransparentPrimitive: (p: Primitive) => { collection.add(p); },
    _context: {} as Context,
  } as unknown as Scene;
  return { scene, collection, pointClouds };
}

class FakePrimitive {
  show = false;
  translucent = false;
  destroyed = false;
  destroy(): void { this.destroyed = true; }
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('Tileset3D – pnts 端到端（不再拦截计 failed）', () => {
  it('pnts 内容正常入队并组装成 PointCloudBatch；随渲染集 show；REPLACE 父隐藏', async () => {
    const requested: string[] = [];
    const resolver = new Map<string, () => void>();
    const batchByUrl = new Map<string, PointCloudBatch>();
    const primByUrl = new Map<string, FakePrimitive>();
    const ctx = {} as Context;
    const loader = vi.fn((_ctx: Context, content: { resolvedUrl: string }) => {
      requested.push(content.resolvedUrl);
      return new Promise<{
        primitives: Primitive[]; textures: GPUTexture[];
        batch: null; primitiveBatches: []; pointBatches: PointCloudBatch[];
      }>((resolve) => {
        resolver.set(content.resolvedUrl, () => {
          if (content.resolvedUrl.endsWith('.pnts')) {
            const batch = new PointCloudBatch(ctx, makeRecords(3));
            batchByUrl.set(content.resolvedUrl, batch);
            resolve({ primitives: [], textures: [], batch: null, primitiveBatches: [], pointBatches: [batch] });
          } else {
            const prim = new FakePrimitive();
            primByUrl.set(content.resolvedUrl, prim);
            resolve({
              primitives: [prim as unknown as Primitive], textures: [], batch: null, primitiveBatches: [],
              pointBatches: [],
            });
          }
        });
      });
    });

    const { scene, pointClouds } = makeFakeScene();
    stubTilesetFetch({
      root: {
        boundingVolume: { sphere: [0, 0, 0, 0.001] },
        geometricError: 1e6,
        content: { uri: 'cloud.pnts' },
        children: [{
          boundingVolume: { sphere: [0, 0, 0, 0.0005] },
          geometricError: 100,
          content: { uri: 'mesh.glb' },
        }],
      },
    });
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json', scene, maximumSseError: 16, _contentLoader: loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCameraForTileset();

    tileset.update(camera);
    expect(requested).toEqual(['http://test/cloud.pnts', 'http://test/mesh.glb']);
    expect(tileset.stats.failed).toBe(0); // 不再被拦截计 failed
    expect(pointClouds.size).toBe(0);

    // 祖先 pnts 先就绪 → 上屏
    resolver.get('http://test/cloud.pnts')!();
    await settle();
    expect(pointClouds.size).toBe(1);
    const batch = batchByUrl.get('http://test/cloud.pnts')!;
    expect(batch.show).toBe(false); // 入集合时先隐藏，由渲染集决定
    tileset.update(camera);
    expect(batch.show).toBe(true);
    expect(tileset.stats.drawn).toBe(1);

    // 子就绪 → REPLACE 父隐藏（点云随瓦片一起隐藏）
    resolver.get('http://test/mesh.glb')!();
    await settle();
    tileset.update(camera);
    expect(batch.show).toBe(false);
    expect(primByUrl.get('http://test/mesh.glb')!.show).toBe(true);
    expect(tileset.stats.drawn).toBe(1);

    // 相机转向上空 → 全部剔除 → 全部隐藏
    camera.setView({
      destination: { lon: 0, lat: 0, height: Camera.EARTH_SCALE },
      orientation: { heading: 0, pitch: Math.PI / 2 },
    });
    tileset.update(camera);
    expect(batch.show).toBe(false);
    expect(tileset.stats.drawn).toBe(0);

    tileset.destroy();
    expect(pointClouds.size).toBe(0);
    expect(batch.destroyed).toBe(true);
  });

  it('LRU 驱逐 pnts 条目：下一帧从 scene.pointClouds 移除并销毁（两段式）', async () => {
    const batches = new Map<string, PointCloudBatch>();
    const resolvers = new Map<string, () => void>();
    const ctx = {} as Context;
    const loader = vi.fn((_ctx: Context, content: { resolvedUrl: string }) => {
      const batch = new PointCloudBatch(ctx, makeRecords(2));
      batches.set(content.resolvedUrl, batch);
      return new Promise<{
        primitives: Primitive[]; textures: GPUTexture[];
        batch: null; primitiveBatches: []; pointBatches: PointCloudBatch[];
      }>((resolve) => {
        resolvers.set(content.resolvedUrl, () =>
          resolve({ primitives: [], textures: [], batch: null, primitiveBatches: [], pointBatches: [batch] })
        );
      });
    });
    const { scene, pointClouds } = makeFakeScene();
    stubTilesetFetch({
      root: {
        boundingVolume: { sphere: [0, 0, 0, 0.001] },
        geometricError: 1e6,
        children: [
          { boundingVolume: { sphere: [0, 0, 0, 0.0005] }, geometricError: 100, content: { uri: 'a.pnts' } },
          { boundingVolume: { sphere: [0, 0, 0, 0.0006] }, geometricError: 100, content: { uri: 'b.pnts' } },
        ],
      },
    });
    const tileset = new Tileset3D({
      url: 'http://test/tileset.json', scene, maximumSseError: 16, cacheCapacity: 1, _contentLoader: loader as never,
    });
    await tileset.ready();
    const camera = makeNadirCameraForTileset();
    tileset.update(camera);
    expect(tileset.stats.requested).toBe(2);

    // a 先就绪 → 入集合并上屏
    resolvers.get('http://test/a.pnts')!();
    await settle();
    const evicted = batches.get('http://test/a.pnts')!;
    tileset.update(camera);
    expect(evicted.show).toBe(true);
    expect(tileset.stats.cached).toBe(1);

    // b 插入 → a 被驱逐进墓碑：延迟销毁第 1 段——a 的批次仍在集合、未销毁
    resolvers.get('http://test/b.pnts')!();
    await settle();
    expect(tileset.stats.cached).toBe(1);
    expect(pointClouds.size).toBe(2);
    expect(evicted.destroyed).toBe(false);

    // 下一次 update 开头 flush 墓碑 → a 的批次从集合移除并销毁；只剩 b
    tileset.update(camera);
    expect(pointClouds.size).toBe(1);
    expect(evicted.destroyed).toBe(true);
    expect(pointClouds.list[0]).toBe(batches.get('http://test/b.pnts'));
    tileset.destroy();
    expect(pointClouds.size).toBe(0);
  });

  it('loadTileContent 真实路径：data: URI 的 pnts 解码为 PointCloudBatch（零网络、零 GPU）', async () => {
    const { loadTileContent } = await import('../../src/tileset/TilesetPrimitive');
    const pnts = new Uint8Array(buildTwoPointPnts());
    const b64 = Buffer.from(pnts).toString('base64');
    const uri = `data:application/octet-stream;base64,${b64}`;
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);
    const tile = {
      sphere: { center: new Cartesian3(1, 0, 0), radius: 0.001 },
      geometricError: 50,
    };
    const built = await loadTileContent(
      {} as Context,
      { uri, resolvedUrl: uri, kind: 'pnts' },
      tileTransformAtEquator(),
      undefined,
      null,
      tile as never,
    );
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(built.primitives).toHaveLength(0);
    expect(built.pointBatches).toHaveLength(1);
    const batch = built.pointBatches![0];
    expect(batch.pointCount).toBe(2);
    expect(batch.baseResolutionMeters).toBe(50);
    expect(batch.center).toEqual({ x: 1, y: 0, z: 0 });
  });
});
