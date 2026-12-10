// SplatPass 的记录型 mock 设备 / encoder（无 GPU，仿 tests/effect/bowSpray.spec.ts）。
// Task 14 建，Task 15–17 复用：记录缓冲、管线、绑定组、每帧调用与 writeBuffer 内容。
// 约定：管线名去掉 'Splat.' 前缀后进 dispatches（Task 15/16 断言用短名 project / radix_histogram）。

import { Matrix4 } from '../../src/math/Matrix4';
import { Camera } from '../../src/scene/Camera';
import { SplatCollection } from '../../src/splats/SplatCollection';
import { SPLAT_CHUNK, SPLAT_SH_WORDS } from '../../src/splats/SplatData';
import type { SplatShDegree } from '../../src/splats/SplatData';
import type { SplatGpuChunk, SplatRenderable } from '../../src/splats/SplatModel';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import { SplatPass } from '../../src/scene/passes/SplatPass';
import type { Context } from '../../src/renderer/Context';

// node 环境无 WebGPU 全局枚举 —— 与 bowSpray.spec.ts 同款补桩（合并写入，避免别的 spec
// 先放了一份缺 INDEX / INDIRECT 的桩时 `??=` 不再补齐）。
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage = {
  ...((g.GPUBufferUsage as Record<string, number> | undefined) ?? {}),
  STORAGE: 128, UNIFORM: 64, COPY_DST: 8, COPY_SRC: 4, VERTEX: 32, INDEX: 16, INDIRECT: 256,
};
g.GPUShaderStage = {
  ...((g.GPUShaderStage as Record<string, number> | undefined) ?? {}),
  VERTEX: 1, FRAGMENT: 2, COMPUTE: 4,
};

export interface FakeBuffer {
  label: string;
  size: number;
  usage: number;
  destroyed: boolean;
  destroy(): void;
}

export interface BufferRecord { label: string; size: number; usage: number; buffer: FakeBuffer; }

export interface BGLRecord {
  label?: string;
  entries: readonly GPUBindGroupLayoutEntry[];
}

export interface PipelineLayoutRecord {
  label?: string;
  bindGroupLayouts: readonly BGLRecord[];
}

export interface PipelineRecord {
  kind: 'compute' | 'render';
  label: string;
  entryPoint?: string;
  layout: PipelineLayoutRecord;
}

export interface BindGroupRecord {
  label?: string;
  layout: BGLRecord;
  entries: readonly GPUBindGroupEntry[];
}

export interface DispatchRecord { pipeline: string; kind: 'direct' | 'indirect'; x: number; }

export interface BoundGroupRecord { index: number; group: unknown; offsets?: readonly number[]; }

export interface ComputePassRecord {
  label?: string;
  dispatches: DispatchRecord[];
  boundGroups: BoundGroupRecord[];
}

export interface RenderPassRecord {
  descriptor: GPURenderPassDescriptor;
  pipeline: string | null;
  boundGroups: BoundGroupRecord[];
  draws: Array<Record<string, unknown>>;
}

export interface SplatHarness {
  pass: SplatPass;
  collection: SplatCollection;
  camera: Camera;
  target: GPUTextureView;
  depthView: GPUTextureView;
  encoder: GPUCommandEncoder;
  /** encoder 上的方法调用（beginComputePass / beginRenderPass …）；空集合必须为空。 */
  calls: string[];
  buffers: BufferRecord[];
  bindGroupLayouts: BGLRecord[];
  bindGroups: BindGroupRecord[];
  pipelines: PipelineRecord[];
  computePasses: ComputePassRecord[];
  renderPasses: RenderPassRecord[];
  /** 标签 → 最近一次 writeBuffer 的字节副本。 */
  writes: Map<string, Uint8Array>;
  bindGroupEntries(bg: unknown): Map<number, GPUBindGroupEntry['resource']>;
  bufferByLabel(label: string): FakeBuffer | undefined;
  resetRecords(): void;
}

export interface SplatHarnessOptions {
  preferredFormat?: GPUTextureFormat;
  maxStorageBufferBindingSize?: number;
  deviceLost?: boolean;
}

function fakeBuffer(label: string, size: number, usage = 0): FakeBuffer {
  const buffer: FakeBuffer = {
    label,
    size,
    usage,
    destroyed: false,
    destroy() { buffer.destroyed = true; },
  };
  return buffer;
}

function toBytes(data: BufferSource): Uint8Array {
  if (data instanceof ArrayBuffer) return new Uint8Array(data.slice(0));
  const view = data as ArrayBufferView;
  return new Uint8Array(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength));
}

function pipelineName(pipeline: unknown): string {
  const label = (pipeline as { label?: unknown } | null)?.label;
  const name = typeof label === 'string' ? label : String(pipeline);
  return name.replace(/^Splat\./, '');
}

/** 构造一个只读的 SplatRenderable 桩：恒就绪 / 可见，按 SPLAT_CHUNK 切分假 GPU 分块。 */
export function makeStubModel(count: number, degree: SplatShDegree): SplatRenderable {
  const chunks: SplatGpuChunk[] = [];
  for (let start = 0, index = 0; start < count; start += SPLAT_CHUNK, index++) {
    const c = Math.min(SPLAT_CHUNK, count - start);
    const shSize = degree === 0 ? 4 : c * SPLAT_SH_WORDS[degree] * 4;
    chunks.push({
      count: c,
      statics: fakeBuffer(`Splat.chunkStatics#${index}`, c * 64) as unknown as GPUBuffer,
      sh: fakeBuffer(`Splat.chunkSh#${index}`, shSize) as unknown as GPUBuffer,
    });
  }
  const model = {
    isReady: true,
    show: true,
    splatCount: count,
    data: null,
    gpu: { chunks },
    modelMatrix: Matrix4.identity(),
    scale: 1 / Camera.EARTH_SCALE,
    axisFix: [1, 0, 0, 0, 1, 0, 0, 0, 1] as readonly number[],
    _attach(_notify: () => void): void { /* mock */ },
    _detach(): void { /* mock */ },
  };
  return model as unknown as SplatRenderable;
}

/**
 * 记录型 harness：真实的 SplatCollection 与 SplatPass，假的 device / context / encoder。
 * `buffers` 只记录 pass 自己经 device.createBuffer 建的（相机 UBO 由 Scene 传入，不计入）。
 */
export function makeSplatHarness(options: SplatHarnessOptions = {}): SplatHarness {
  const calls: string[] = [];
  const buffers: BufferRecord[] = [];
  const bindGroupLayouts: BGLRecord[] = [];
  const bindGroups: BindGroupRecord[] = [];
  const pipelines: PipelineRecord[] = [];
  const computePasses: ComputePassRecord[] = [];
  const renderPasses: RenderPassRecord[] = [];
  const writes = new Map<string, Uint8Array>();
  const entryMaps = new WeakMap<object, Map<number, GPUBindGroupEntry['resource']>>();

  const device = {
    limits: {
      maxStorageBufferBindingSize: options.maxStorageBufferBindingSize ?? 1 << 30,
    },
    createBuffer: (d: { label?: string; size: number; usage?: number }) => {
      const buffer = fakeBuffer(d.label ?? '', d.size, d.usage ?? 0);
      buffers.push({ label: buffer.label, size: d.size, usage: buffer.usage, buffer });
      return buffer;
    },
    createShaderModule: (d: { label?: string }) => ({ label: d.label }),
    createBindGroupLayout: (d: BGLRecord) => {
      const record: BGLRecord = { label: d.label, entries: d.entries };
      bindGroupLayouts.push(record);
      return record;
    },
    createPipelineLayout: (d: PipelineLayoutRecord) => ({ label: d.label, bindGroupLayouts: d.bindGroupLayouts }),
    createComputePipeline: (d: {
      label?: string; layout: PipelineLayoutRecord;
      compute: { module: unknown; entryPoint: string };
    }) => {
      const record: PipelineRecord = {
        kind: 'compute', label: d.label ?? '', entryPoint: d.compute.entryPoint, layout: d.layout,
      };
      pipelines.push(record);
      return record;
    },
    createRenderPipeline: (d: {
      label?: string; layout: PipelineLayoutRecord;
      vertex: { entryPoint: string }; fragment?: { entryPoint: string };
    }) => {
      const record: PipelineRecord = {
        kind: 'render', label: d.label ?? '', entryPoint: d.fragment?.entryPoint ?? d.vertex.entryPoint,
        layout: d.layout,
      };
      pipelines.push(record);
      return record;
    },
    createBindGroup: (d: { label?: string; layout: BGLRecord; entries: readonly GPUBindGroupEntry[] }) => {
      const record: BindGroupRecord = { label: d.label, layout: d.layout, entries: d.entries };
      bindGroups.push(record);
      entryMaps.set(record, new Map(d.entries.map((e) => [e.binding, e.resource])));
      return record;
    },
  };

  const context = {
    device,
    preferredFormat: options.preferredFormat ?? 'bgra8unorm',
    deviceLost: options.deviceLost ?? false,
    drawingBufferWidth: 1000,
    drawingBufferHeight: 1000,
    writeBuffer: (buffer: FakeBuffer, _offset: number, data: BufferSource) => {
      writes.set(buffer.label, toBytes(data));
    },
  };

  const camera = {
    viewMatrix: { values: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) },
    projectionMatrix: { values: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.1, 0, 0, -1, 0]) },
    viewProjectionMatrix: { values: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.1, 0, 0, -1, 0]) },
    position: { x: 0, y: 0, z: 0 },
    frustum: { near: 1, far: 1000, fov: Math.PI / 3, aspectRatio: 1 },
  } as unknown as Camera;

  const target = {} as GPUTextureView;
  const depthView = {} as GPUTextureView;
  const gbuffer = { getDepthView: () => depthView } as unknown as GBufferPass;
  // 相机 UBO 由 Scene 传入（不属于 pass 自建缓冲），不记入 buffers。
  const cameraBuffer = fakeBuffer('Scene.CameraUBO', 336, 0x40 | 0x8) as unknown as GPUBuffer;
  const collection = new SplatCollection();

  const encoder = {
    beginComputePass: (descriptor?: { label?: string }) => {
      calls.push('beginComputePass');
      const record: ComputePassRecord = { label: descriptor?.label, dispatches: [], boundGroups: [] };
      computePasses.push(record);
      let current: string | null = null;
      return {
        setPipeline(pipeline: unknown) { current = pipelineName(pipeline); },
        setBindGroup(index: number, group: unknown, offsets?: readonly number[]) {
          record.boundGroups.push({ index, group, ...(offsets !== undefined ? { offsets } : {}) });
        },
        dispatchWorkgroups(x: number) {
          record.dispatches.push({ pipeline: current ?? '', kind: 'direct', x });
        },
        dispatchWorkgroupsIndirect(_buffer: unknown, offset: number) {
          record.dispatches.push({ pipeline: current ?? '', kind: 'indirect', x: offset });
        },
        end() { /* mock */ },
      };
    },
    beginRenderPass: (descriptor: GPURenderPassDescriptor) => {
      calls.push('beginRenderPass');
      const record: RenderPassRecord = { descriptor, pipeline: null, boundGroups: [], draws: [] };
      renderPasses.push(record);
      return {
        setPipeline(pipeline: unknown) { record.pipeline = pipelineName(pipeline); },
        setIndexBuffer() { /* mock */ },
        setBindGroup(index: number, group: unknown, offsets?: readonly number[]) {
          record.boundGroups.push({ index, group, ...(offsets !== undefined ? { offsets } : {}) });
        },
        drawIndexedIndirect(buffer: unknown, offset: number) {
          record.draws.push({ kind: 'drawIndexedIndirect', buffer, offset });
        },
        end() { /* mock */ },
      };
    },
  } as unknown as GPUCommandEncoder;

  const pass = new SplatPass(
    context as unknown as Context,
    gbuffer,
    cameraBuffer,
    collection,
    options.preferredFormat ?? 'bgra8unorm',
  );

  return {
    pass,
    collection,
    camera,
    target,
    depthView,
    encoder,
    calls,
    buffers,
    bindGroupLayouts,
    bindGroups,
    pipelines,
    computePasses,
    renderPasses,
    writes,
    bindGroupEntries: (bg: unknown) => entryMaps.get(bg as object) ?? new Map(),
    bufferByLabel: (label: string) => {
      for (let i = buffers.length - 1; i >= 0; i--) if (buffers[i].label === label) return buffers[i].buffer;
      return undefined;
    },
    resetRecords: () => {
      calls.length = 0;
      computePasses.length = 0;
      renderPasses.length = 0;
      writes.clear();
    },
  };
}
