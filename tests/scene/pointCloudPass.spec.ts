/**
 * pointCloudPass.spec.ts – PointCloudPass 每帧分配复用（W3-C T4）专项单测。
 *
 * 核心方法：对拍 + 输入往返，证明「复用」不改变任何绘制语义：
 *  - 剔除判定与参考实现（`renderer/Frustum` + `Cartesian3`，即改造前调用的 API）逐位一致
 *    （多相机 × 120+ 个中心/半径组合，含贴近视锥边界的大量样本）；
 *  - 重复 execute：绘制序列 / 绑定组偏移 / 实例缓冲 / 管线 / GPU 缓冲零新建，
 *    参数写视图对象复用；格式与 toneMapped 往返按缓存键精确复用原管线对象；
 *  - scratch（可见批次数组、视锥平面缓冲、参数写视图）跨调用不串帧：
 *    相机往返、隐藏/显示、批次数跨容量增长后输出立即跟随当前输入。
 *
 * 红证明说明（每条断言被破坏时谁会变红）：
 *  - 重复 execute 断言红 = 复用破坏了状态（重建管线/缓冲/视图或绘制顺序变了）；
 *  - 对拍断言红 = 内联视锥数学（`_extractFrustumPlanes` / `_sphereIntersectsFrustum`）
 *    与 Frustum 参考实现出现分歧（含归一化阈值 / 平面顺序 / 比较边界）；
 *  - 往返断言红 = scratch 引用跨帧泄漏、缓存失效缺失或管线字段缓存键不对。
 */
import { describe, expect, it, vi } from 'vitest';
import { PointCloudPass, POINT_CLOUD_PARAMS_STRIDE } from '../../src/scene/passes/PointCloudPass';
import {
  PointCloudBatch,
  PointCloudCollection,
  POINT_CLOUD_EARTH_RADIUS,
} from '../../src/scene/PointCloudCollection';
import type { PointCloudRecords } from '../../src/scene/PointCloudCollection';
import { Camera } from '../../src/scene/Camera';
import { Frustum } from '../../src/renderer/Frustum';
import { Cartesian3 } from '../../src/math/Cartesian3';
import type { Context } from '../../src/renderer/Context';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';

// node 环境无 WebGPU 全局枚举 —— 桩范式照 tests/tileset/pntsIntegration.spec.ts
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
/** 每批参数在打包缓冲里占的 float 数（256 B / 4 = 64）。 */
const PARAMS_FLOATS_PER_BATCH = POINT_CLOUD_PARAMS_STRIDE / 4;

// ── 记录型假 device / 编码器（照 pntsIntegration.spec.ts）──────────────────────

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

interface RecordedPass {
  label: string;
  /** beginRenderPass 的完整描述符（GPU 成本契约：附件 load/store、深度只读）。 */
  desc: GPURenderPassDescriptor & { label?: string };
  pipeline: unknown;
  bindGroups: Array<{ index: number; group: unknown; offsets?: number[] }>;
  vertexBuffers: Array<{ slot: number; buffer: unknown }>;
  /** setIndexBuffer 的 indexFormat（按调用顺序）。 */
  indexFormats: string[];
  draws: Array<[number, number]>;
}

interface PassHarness {
  context: Context;
  encoder: GPUCommandEncoder;
  scenePasses: RecordedPass[];
  pipelines: Array<{ label?: string; desc: GPURenderPipelineDescriptor }>;
  buffers: FakeBuffer[];
  depthView: GPUTextureView;
  /** Context.writeBuffer 间谍（pass 写批参数 / 帧参数走这里）。 */
  writeBuffer: ReturnType<typeof vi.fn>;
  /** device.queue.writeBuffer 间谍（batch 实例缓冲上传走这里）。 */
  queueWriteBuffer: ReturnType<typeof vi.fn>;
}

function makePassHarness(): PassHarness {
  const depthView = { label: 'fake-depth-view' } as unknown as GPUTextureView;
  const pipelines: PassHarness['pipelines'] = [];
  const buffers: FakeBuffer[] = [];
  const scenePasses: RecordedPass[] = [];
  const queueWriteBuffer = vi.fn();
  const writeBuffer = vi.fn();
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
    queue: { writeBuffer: queueWriteBuffer, submit: vi.fn() },
  };
  const encoder = {
    beginRenderPass: (desc: GPURenderPassDescriptor & { label?: string }) => {
      const rec: RecordedPass = {
        label: desc.label ?? '',
        desc,
        pipeline: null,
        bindGroups: [],
        vertexBuffers: [],
        indexFormats: [],
        draws: [],
      };
      scenePasses.push(rec);
      return {
        setPipeline: (p: unknown) => { rec.pipeline = p; },
        setBindGroup: (index: number, group: unknown, offsets?: number[]) => {
          rec.bindGroups.push({ index, group, offsets });
        },
        setVertexBuffer: (slot: number, buffer: unknown) => { rec.vertexBuffers.push({ slot, buffer }); },
        setIndexBuffer: (_buffer: unknown, format?: GPUIndexFormat) => { rec.indexFormats.push(String(format)); },
        drawIndexed: (indexCount: number, instanceCount: number) => {
          rec.draws.push([indexCount, instanceCount]);
        },
        end: () => { /* no-op */ },
      };
    },
  } as unknown as GPUCommandEncoder;
  const context = {
    device,
    deviceLost: false,
    writeBuffer,
  } as unknown as Context;
  return { context, encoder, scenePasses, pipelines, buffers, depthView, writeBuffer, queueWriteBuffer };
}

function makeGbuffer(depthView: GPUTextureView): GBufferPass {
  return { getDepthView: () => depthView } as unknown as GBufferPass;
}

// ── 数据 / 相机 / 参考实现 ────────────────────────────────────────────────────

function makeRecords(
  count: number,
  center: { x: number; y: number; z: number } = { x: 1, y: 0, z: 0 },
  radiusMeters = 100,
): PointCloudRecords {
  const positions = new Float32Array(count * 3);
  const colors = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = i * 0.1; // 相对中心的米制小偏移（有限数）
    colors[i] = 0xff0000ff;
  }
  return { positions, colors, center, radiusMeters };
}

function makeCamera(
  destination: { lon: number; lat: number; height: number },
  heading = 0,
  pitch = -Math.PI / 2,
): Camera {
  const camera = new Camera();
  camera.setView({ destination, orientation: { heading, pitch } });
  return camera;
}

/** 参考实现：与改造前 `_visibleBatches` 完全相同的 Frustum + Cartesian3 判定。 */
function referenceVisible(
  collection: PointCloudCollection,
  camera: Camera | null,
): PointCloudBatch[] {
  const batches = collection.list.filter((b) => b.show && b.pointCount > 0);
  if (!camera) return batches;
  const frustum = Frustum.fromViewProjection(camera.viewProjectionMatrix);
  return batches.filter((b) => frustum.intersectsSphere(
    new Cartesian3(b.center.x, b.center.y, b.center.z),
    b.radius,
  ));
}

function makeCameraBuffer(): GPUBuffer {
  return new FakeBuffer({ label: 'cam', size: 336 }) as unknown as GPUBuffer;
}

function makeTarget(): GPUTextureView {
  return { label: 'target' } as unknown as GPUTextureView;
}

/** 取最近一次 execute 写入的批参数视图（每次 execute 依次写：批参数、帧参数）。 */
function lastParamsWrite(h: PassHarness): Float32Array {
  const calls = h.writeBuffer.mock.calls;
  return calls[calls.length - 2][2] as Float32Array;
}

// ── ① 重复执行零新建 / 参数视图复用 ─────────────────────────────────────────

describe('PointCloudPass – 分配复用：重复执行零新建、绘制序列不变', () => {
  it('同相机同集合重复 execute：管线/缓冲零新建、绘制序列与偏移一致、参数写视图同一对象', () => {
    const h = makePassHarness();
    const collection = new PointCloudCollection();
    const b1 = collection.add(new PointCloudBatch(h.context, makeRecords(3)));
    const b2 = collection.add(new PointCloudBatch(
      h.context, makeRecords(2, { x: 1, y: 0.00005, z: 0 }),
    ));
    const pass = new PointCloudPass(
      h.context, makeGbuffer(h.depthView), makeCameraBuffer(), collection, 'bgra8unorm',
    );
    pass.updateCamera(makeCamera({ lon: 0, lat: 0, height: R }));
    const target = makeTarget();

    // 帧 1
    pass.execute(h.encoder, target, 0);
    const pipelinesAfterFirst = h.pipelines.length;
    const buffersAfterFirst = h.buffers.length;
    const first = h.scenePasses[0];
    const firstPipeline = first.pipeline;
    const drawsFirst = first.draws.map((d) => [...d]);
    const offsetsFirst = first.bindGroups
      .filter((bg) => bg.index === 1)
      .map((bg) => [...(bg.offsets ?? [])]);
    expect(drawsFirst).toEqual([[6, 3], [6, 2]]);
    expect(offsetsFirst).toEqual([[0], [POINT_CLOUD_PARAMS_STRIDE]]);
    expect(h.pipelines.length).toBe(1);

    // 实例缓冲：execute 中惰性创建；测试里再取返回同一对象且不新建缓冲
    const inst1 = b1.getInstanceBuffer();
    const inst2 = b2.getInstanceBuffer();
    expect(h.buffers.length).toBe(buffersAfterFirst);
    expect(first.vertexBuffers.map((v) => v.slot)).toEqual([0, 1, 1]);
    expect(first.vertexBuffers.filter((v) => v.slot === 1).map((v) => v.buffer))
      .toEqual([inst1, inst2]);

    // 每次 execute 两笔 writeBuffer：批参数（长度随可见数）、帧参数（4 floats）
    expect(h.writeBuffer.mock.calls.length).toBe(2);
    const paramsView1 = h.writeBuffer.mock.calls[0][2] as Float32Array;
    const paramsBuffer1 = h.writeBuffer.mock.calls[0][0] as GPUBuffer;
    const frameWrite1 = h.writeBuffer.mock.calls[1][2] as Float32Array;
    expect(paramsView1.length).toBe(2 * PARAMS_FLOATS_PER_BATCH);
    expect(frameWrite1.length).toBe(4);
    // 批 0 参数内容：center (1,0,0) → hi=(1,0,0)、lo=(0,0,0)；params=(2, 0, 1, 64)
    expect(Array.from(paramsView1.slice(0, 12))).toEqual([1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 64]);

    // 帧 2：完全相同的输入
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses.length).toBe(2);
    const second = h.scenePasses[1];
    expect(second.draws).toEqual(drawsFirst);
    expect(second.bindGroups.filter((bg) => bg.index === 1).map((bg) => [...(bg.offsets ?? [])]))
      .toEqual(offsetsFirst);
    expect(second.pipeline).toBe(firstPipeline);
    expect(second.vertexBuffers.filter((v) => v.slot === 1).map((v) => v.buffer))
      .toEqual([inst1, inst2]);
    expect(h.pipelines.length).toBe(pipelinesAfterFirst);
    expect(h.buffers.length).toBe(buffersAfterFirst);

    // 参数写视图复用：批次数相同 → 同一 Float32Array 对象、同一 GPU 缓冲
    // （红证明：若 `_paramsViewFor` 每次 subarray，则 toBe 失败）
    expect(h.writeBuffer.mock.calls.length).toBe(4);
    const paramsView2 = h.writeBuffer.mock.calls[2][2] as Float32Array;
    expect(paramsView2).toBe(paramsView1);
    expect(h.writeBuffer.mock.calls[2][0]).toBe(paramsBuffer1);
    expect(h.writeBuffer.mock.calls[3][2]).toBe(frameWrite1); // 帧参数打包数组同样复用

    pass.destroy();
  });

  it('管线字段缓存：格式 / toneMapped 往返按缓存键复用已有管线对象，不重复创建', () => {
    const h = makePassHarness();
    const collection = new PointCloudCollection();
    collection.add(new PointCloudBatch(h.context, makeRecords(1)));
    const pass = new PointCloudPass(
      h.context, makeGbuffer(h.depthView), makeCameraBuffer(), collection, 'bgra8unorm',
    );
    pass.updateCamera(makeCamera({ lon: 0, lat: 0, height: R }));
    const target = makeTarget();

    pass.execute(h.encoder, target, 0);
    expect(h.pipelines.length).toBe(1);
    const p0 = h.scenePasses[0].pipeline;

    pass.setTargetFormat('rgba16float');
    pass.execute(h.encoder, target, 0);
    expect(h.pipelines.length).toBe(2);
    const p1 = h.scenePasses[1].pipeline;
    expect(p1).not.toBe(p0);

    // 切回 bgra8unorm：键命中 _pipelines 缓存，不新建管线；且渲染用回 p0
    pass.setTargetFormat('bgra8unorm');
    pass.execute(h.encoder, target, 0);
    expect(h.pipelines.length).toBe(2);
    expect(h.scenePasses[2].pipeline).toBe(p0);

    // rgba16float + toneMapped=false → 线性标志 0（第三种键）→ 新建
    pass.setTargetFormat('rgba16float');
    pass.setToneMapped(false);
    pass.execute(h.encoder, target, 0);
    expect(h.pipelines.length).toBe(3);
    const p2 = h.scenePasses[3].pipeline;
    expect(p2).not.toBe(p1);
    expect(p2).not.toBe(p0);

    // toneMapped 回 true → 键 rgba16float:1 → 复用 p1（字段缓存命中）
    pass.setToneMapped(true);
    pass.execute(h.encoder, target, 0);
    expect(h.pipelines.length).toBe(3);
    expect(h.scenePasses[4].pipeline).toBe(p1);

    pass.destroy();
    const passesAfterDestroy = h.scenePasses.length;
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses.length).toBe(passesAfterDestroy);
  });
});

// ── ② 剔除判定对拍（与 Frustum 参考实现逐位一致）─────────────────────────────

describe('PointCloudPass – 剔除判定与 Frustum 参考实现逐位一致（对拍）', () => {
  it('多相机 × 125 批次（球面网格 × 4 档半径 + 隐藏/空批次）：debugStats 与绘制序列逐项相同', () => {
    const h = makePassHarness();
    const collection = new PointCloudCollection();
    const ctx = h.context;
    // 基准批次：可见 / 相机背后 / 远处 / 隐藏 / 空批次
    collection.add(new PointCloudBatch(ctx, makeRecords(3)));
    collection.add(new PointCloudBatch(ctx, makeRecords(4, { x: -1, y: 0, z: 0 })));
    collection.add(new PointCloudBatch(ctx, makeRecords(5, { x: 5, y: 0, z: 0 }, 1000)));
    const hidden = collection.add(new PointCloudBatch(ctx, makeRecords(6)));
    hidden.show = false;
    collection.add(new PointCloudBatch(ctx, makeRecords(0))); // 空批次：show=true 但 pointCount=0
    // 边界扫频：地球表面球面网格 × 多档半径（大量样本贴近/跨过 6 个视锥平面）
    const radii = [1, 50, 500, 3000];
    let idx = 0;
    for (let ilon = 0; ilon < 6; ilon++) {
      const lon = (ilon * Math.PI) / 3;
      for (let ilat = 0; ilat < 5; ilat++) {
        const lat = -Math.PI / 2 + ((ilat + 0.5) * Math.PI) / 5;
        const cx = Math.cos(lat) * Math.cos(lon);
        const cy = Math.cos(lat) * Math.sin(lon);
        const cz = Math.sin(lat);
        for (const radiusMeters of radii) {
          const count = 1 + (idx % 7);
          collection.add(new PointCloudBatch(
            ctx, makeRecords(count, { x: cx, y: cy, z: cz }, radiusMeters),
          ));
          idx++;
        }
      }
    }
    expect(collection.size).toBe(125);
    const pass = new PointCloudPass(
      ctx, makeGbuffer(h.depthView), makeCameraBuffer(), collection, 'bgra8unorm',
    );
    const target = makeTarget();
    const cameras: Camera[] = [
      makeCamera({ lon: 0, lat: 0, height: R }),
      makeCamera({ lon: 0, lat: 0, height: R }, 0.4, -Math.PI / 2 + 0.35),
      makeCamera({ lon: 0, lat: 0, height: R * 2 }, 0, -Math.PI / 2),
      makeCamera({ lon: 35, lat: 20, height: R }, 1.1, -0.6),
    ];
    let nonEmptyRefChecks = 0;
    for (const camera of cameras) {
      pass.updateCamera(camera);
      const ref = referenceVisible(collection, camera);
      const refPoints = ref.reduce((s, b) => s + b.pointCount, 0);
      // debugStats 与参考一致（这次调用填充的 scratch 不影响随后的 execute 输出）
      expect(pass.debugStats()).toEqual({ visibleBatches: ref.length, visiblePoints: refPoints });
      const before = h.scenePasses.length;
      pass.execute(h.encoder, target, 0);
      if (ref.length === 0) {
        // 空集合：execute 早退，不追加 render pass（红证明：早退丢失 → 多出一条空 pass）
        expect(h.scenePasses.length).toBe(before);
        continue;
      }
      nonEmptyRefChecks++;
      const rec = h.scenePasses[before];
      expect(rec.draws).toEqual(ref.map((b) => [6, b.pointCount] as [number, number]));
      expect(rec.bindGroups.filter((bg) => bg.index === 1).map((bg) => bg.offsets))
        .toEqual(ref.map((_, i) => [i * POINT_CLOUD_PARAMS_STRIDE]));
    }
    // 保证对拍不是空转：4 个相机里至少 3 个有可见批次
    expect(nonEmptyRefChecks).toBeGreaterThanOrEqual(3);
    pass.destroy();
  });

  it('无相机：按 show ∧ pointCount>0 统计与绘制（不剔除）；随后给相机立即收紧，scratch 不残留', () => {
    const h = makePassHarness();
    const collection = new PointCloudCollection();
    collection.add(new PointCloudBatch(h.context, makeRecords(3)));
    collection.add(new PointCloudBatch(h.context, makeRecords(4, { x: -1, y: 0, z: 0 })));
    collection.add(new PointCloudBatch(h.context, makeRecords(0))); // 空批次
    const hidden = collection.add(new PointCloudBatch(h.context, makeRecords(2)));
    hidden.show = false;
    const pass = new PointCloudPass(
      h.context, makeGbuffer(h.depthView), makeCameraBuffer(), collection, 'bgra8unorm',
    );
    const target = makeTarget();
    // 无相机 → 不剔除：a / behind 可见，空批次与 hidden 排除
    expect(pass.debugStats()).toEqual({ visibleBatches: 2, visiblePoints: 7 });
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses[0].draws).toEqual([[6, 3], [6, 4]]);
    // 相机切到 (1,0,0) 上方：只剩批次 0（上一轮 scratch 里有 2 个，不能残留 behind）
    pass.updateCamera(makeCamera({ lon: 0, lat: 0, height: R }));
    expect(pass.debugStats()).toEqual({ visibleBatches: 1, visiblePoints: 3 });
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses[1].draws).toEqual([[6, 3]]);
    pass.destroy();
  });

  it('相机往返 A→B→A：每帧按当前相机即时重算，interleave debugStats 不影响 execute 输出', () => {
    const h = makePassHarness();
    const collection = new PointCloudCollection();
    collection.add(new PointCloudBatch(h.context, makeRecords(3)));           // A 侧
    collection.add(new PointCloudBatch(h.context, makeRecords(5, { x: -1, y: 0, z: 0 }))); // B 侧
    const pass = new PointCloudPass(
      h.context, makeGbuffer(h.depthView), makeCameraBuffer(), collection, 'bgra8unorm',
    );
    const target = makeTarget();
    const camA = makeCamera({ lon: 0, lat: 0, height: R });
    const camB = makeCamera({ lon: 180, lat: 0, height: R });

    pass.updateCamera(camA);
    expect(pass.debugStats()).toEqual({ visibleBatches: 1, visiblePoints: 3 });
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses[0].draws).toEqual([[6, 3]]);

    pass.updateCamera(camB);
    expect(pass.debugStats()).toEqual({ visibleBatches: 1, visiblePoints: 5 });
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses[1].draws).toEqual([[6, 5]]);

    // 回 A：scratch 上轮被 B 的结果覆写过，必须重新得出 A 的可见集
    pass.updateCamera(camA);
    expect(pass.debugStats()).toEqual({ visibleBatches: 1, visiblePoints: 3 });
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses[2].draws).toEqual([[6, 3]]);
    expect(h.scenePasses[2].bindGroups.filter((bg) => bg.index === 1).map((bg) => bg.offsets))
      .toEqual([[0]]);
    pass.destroy();
  });
});

// ── ③ 容量增长 / 参数视图与缓冲生命周期 ─────────────────────────────────────

describe('PointCloudPass – 批参数缓冲容量增长与视图生命周期', () => {
  it('跨容量增长（1 → 17 批）触发旧批参数缓冲销毁 + 新视图；缩回后写入长度/内容跟随当前可见数', () => {
    const h = makePassHarness();
    const collection = new PointCloudCollection();
    const batches: PointCloudBatch[] = [];
    for (let i = 0; i < 17; i++) {
      batches.push(collection.add(new PointCloudBatch(h.context, makeRecords(i + 1))));
    }
    const pass = new PointCloudPass(
      h.context, makeGbuffer(h.depthView), makeCameraBuffer(), collection, 'bgra8unorm',
    );
    pass.updateCamera(makeCamera({ lon: 0, lat: 0, height: R }));
    const target = makeTarget();

    // 第 1 帧：只露批次 0 → 首建容量 16 的批参数缓冲
    for (let i = 1; i < 17; i++) batches[i].show = false;
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses[0].draws).toEqual([[6, 1]]);
    let paramBuffers = h.buffers.filter((b) => b.label === 'PointCloud.BatchParams');
    expect(paramBuffers.length).toBe(1);
    expect(paramBuffers[0].destroyed).toBe(false);
    expect(paramBuffers[0].size).toBe(16 * POINT_CLOUD_PARAMS_STRIDE);
    expect(lastParamsWrite(h).length).toBe(PARAMS_FLOATS_PER_BATCH);

    // 第 2 帧：17 批全部可见 → 跨容量：旧缓冲 destroy、新缓冲容量 32、视图重建
    for (const b of batches) b.show = true;
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses[1].draws.length).toBe(17);
    expect(h.scenePasses[1].draws[16]).toEqual([6, 17]);
    paramBuffers = h.buffers.filter((b) => b.label === 'PointCloud.BatchParams');
    expect(paramBuffers.length).toBe(2);
    expect(paramBuffers[0].destroyed).toBe(true); // 红证明：增长若不销毁旧缓冲 → false 失败
    expect(paramBuffers[1].destroyed).toBe(false);
    expect(paramBuffers[1].size).toBe(32 * POINT_CLOUD_PARAMS_STRIDE);
    const data17 = lastParamsWrite(h);
    expect(data17.length).toBe(17 * PARAMS_FLOATS_PER_BATCH);
    for (const i of [0, 1, 16]) {
      const base = i * PARAMS_FLOATS_PER_BATCH;
      // center 归一化 (1,0,0)：hi=(1,0,0)、lo=(0,0,0)；params=(pointSizePx=2, atten=0, min=1, max=64)
      expect(Array.from(data17.slice(base, base + 12)))
        .toEqual([1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 64]);
    }

    // 第 3 帧：缩回 1 批 → 写入长度 64、内容是批次 0
    for (let i = 1; i < 17; i++) batches[i].show = false;
    pass.execute(h.encoder, target, 0);
    expect(h.scenePasses[2].draws).toEqual([[6, 1]]);
    const data1 = lastParamsWrite(h);
    expect(data1.length).toBe(PARAMS_FLOATS_PER_BATCH);
    expect(Array.from(data1.slice(0, 12))).toEqual([1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 64]);

    // 第 4 帧：回到 17 批 → 视图按当前批次数重建（单槽缓存只保留最近批次数）
    for (const b of batches) b.show = true;
    pass.execute(h.encoder, target, 0);
    const data17again = lastParamsWrite(h);
    expect(data17again.length).toBe(17 * PARAMS_FLOATS_PER_BATCH);
    expect(data17again[16 * PARAMS_FLOATS_PER_BATCH + 8]).toBe(2);
    expect(h.pipelines.length).toBe(1); // 全程未换格式/色调 → 管线零新建
    pass.destroy();
  });
});

// ── ④ GPU 成本契约（W4-F points-1m 背压归因）────────────────────────────────────

/**
 * 钉住 PointCloudPass 每帧的 GPU 工作形态，供逐 pass 消融（.omc/tmp/w4-gpu-probe）与后续优化对照：
 * 每帧恰好 1 个 render pass（颜色 load/store + 只读深度）、每点 6 次顶点调用（两三角形 + 恒等索引，
 * 对角线 (−1,−1)→(1,1)）、管线 = triangle-list / 不剔除 / 深度 less-equal 不写 / src-alpha 混合。
 * 红证明：把 loadOp 改成 'clear'、深度改可写、拓扑改 triangle-strip、顶点数或角点顺序一变，本组立刻变红——
 * 任何改动 GPU 成本的拓扑 / 状态调整都必须显式经过这里。
 */
describe('PointCloudPass – GPU 成本契约：每帧 1 个 render pass、6 顶点/点、只读深度、混合状态', () => {
  it('多批次同帧只开 1 个 render pass（颜色 load/store + 深度只读），每批 drawIndexed(6, n) + uint16 索引', () => {
    const h = makePassHarness();
    const collection = new PointCloudCollection();
    collection.add(new PointCloudBatch(h.context, makeRecords(3)));
    collection.add(new PointCloudBatch(h.context, makeRecords(5, { x: 1, y: 0.00005, z: 0 })));
    const pass = new PointCloudPass(
      h.context, makeGbuffer(h.depthView), makeCameraBuffer(), collection, 'bgra8unorm',
    );
    pass.updateCamera(makeCamera({ lon: 0, lat: 0, height: R }));
    const target = makeTarget();

    pass.execute(h.encoder, target, 0);
    pass.execute(h.encoder, target, 1);
    expect(h.scenePasses.length).toBe(2); // 每帧恰好 1 个 render pass（红证明：按批开 pass → 4）
    for (const rec of h.scenePasses) {
      expect(rec.label).toBe('Point Cloud Pass');
      const colorAtts = Array.from(rec.desc.colorAttachments ?? []);
      expect(colorAtts).toHaveLength(1);
      // 颜色：load（叠加在已光照场景色上，不清屏）+ store
      expect(colorAtts[0]).toEqual({ view: target, loadOp: 'load', storeOp: 'store' });
      // 深度：只读挂 GBuffer 深度（depthReadOnly 时不带 load/store op）
      expect(rec.desc.depthStencilAttachment).toEqual({ view: h.depthView, depthReadOnly: true });
      expect(rec.indexFormats).toEqual(['uint16']);
      expect(rec.draws).toEqual([[6, 3], [6, 5]]);
    }
    pass.destroy();
  });

  it('绘制形态：quad 6 顶点两三角形（对角线 (−1,−1)→(1,1)）+ 恒等索引；管线 triangle-list / 不剔除 / 深度 less-equal 不写 / src-alpha 混合', () => {
    const h = makePassHarness();
    const collection = new PointCloudCollection();
    collection.add(new PointCloudBatch(h.context, makeRecords(2)));
    const pass = new PointCloudPass(
      h.context, makeGbuffer(h.depthView), makeCameraBuffer(), collection, 'bgra8unorm',
    );
    pass.updateCamera(makeCamera({ lon: 0, lat: 0, height: R }));
    pass.execute(h.encoder, makeTarget(), 0);

    // 共享 quad / 索引：前两笔 device.queue.writeBuffer（之后才是批次实例缓冲上传）
    const quad = h.queueWriteBuffer.mock.calls[0][2] as Float32Array;
    const indices = h.queueWriteBuffer.mock.calls[1][2] as Uint16Array;
    expect(Array.from(quad)).toEqual([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]);
    expect(Array.from(indices)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(indices.BYTES_PER_ELEMENT).toBe(2);

    expect(h.pipelines).toHaveLength(1);
    const d = h.pipelines[0].desc;
    expect(d.primitive).toEqual({ topology: 'triangle-list', cullMode: 'none' });
    expect(d.depthStencil).toEqual({ format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' });
    const blend = {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
    expect(d.fragment?.targets).toEqual([{ format: 'bgra8unorm', blend }]);
    expect(Array.from(d.vertex?.buffers ?? [])).toEqual([
      { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] },
      {
        arrayStride: 16, stepMode: 'instance',
        attributes: [
          { shaderLocation: 1, offset: 0, format: 'float32x3' },
          { shaderLocation: 2, offset: 12, format: 'uint32' },
        ],
      },
    ]);
    pass.destroy();
  });
});
