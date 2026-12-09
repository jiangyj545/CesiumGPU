import { beforeAll, describe, expect, it, vi } from 'vitest';
import {
  POINT_BATCH_INSTANCE_BYTES,
  POINT_BATCH_QUAD_VERTICES,
  POINT_BATCH_UNIFORM_BYTES,
  POINT_BATCH_WGSL,
  POINT_BATCH_WORDS_PER_INSTANCE,
  PointBatchGeometry,
  packPointColor,
  pointSizePx,
  unpackPointColor,
} from '../../src/geometry/PointBatchGeometry';
import {
  OUTLINE_ENTROPY_BINS,
  OUTLINE_HALO_UNIFORM_BYTES,
  OUTLINE_HALO_WGSL,
  OutlineHaloPass,
  computeStructureEntropy,
  normalOctantBin,
  shannonEntropyBits,
} from '../../src/postprocessing/OutlineHaloPass';
import {
  DEFAULT_BURN_DURATION_MIN,
  FIRE_BURNED,
  FIRE_BURNING,
  FUEL_BURN_DURATION_FACTOR,
  FIRE_INTACT,
  FIRE_PALETTE,
  FIRE_PALETTE_SIZE,
  FUEL_BASE_SPREAD_RATE,
  FireSpreadCA,
  createFireMesh,
  firePaletteSlot,
  rothermelSpreadRate,
  type FireSpreadCAOptions,
} from '../../src/analysis/FireSpreadCA';
import { ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';
import { Camera } from '../../src/scene/Camera';
import type { Context } from '../../src/renderer/Context';
import {
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  ruleSensitivity,
  structDef,
} from '../shaders/wgslUniformLayout';

/**
 * 任务包 D — GPU 散点（quad instancing）+ 结构熵描边 + 林火 CA（纯 CPU / 字符串 /
 * 记录型桩 device，桩范式沿用 tests/cfdGeoSlice.spec.ts）：
 *   1. 点批 buffer 布局 / 容量增长 / 增量追加 / 动态更新 / quad 6 顶点 + 恒等索引、
 *      颜色打包、尺寸衰减单调、execute 的 UBO（viewProj + camPos + viewport + params）、
 *      setTargetFormat 只重建管线、WGSL 文本与 uniform 布局守卫；
 *   2. 描边：WGSL 含熵函数 / 边缘阈值 uniform / @binding(1) 法线纹理 / uv→NDC 翻转、
 *      BGL（float 纹理 + depth 纹理 + filtering 采样器）、1×1 占位降级、视图身份变化才
 *      重建 bind group、execute UBO 内容、CPU 熵参考实现；
 *   3. 林火：无风平地圆形蔓延（半径 ≈ R·t ±10%）、上坡加速、逆风减速、湿度 100% 不蔓延、
 *      确定性、面积守恒、燃尽、贴地面网格几何。
 */

const ES = Camera.EARTH_SCALE;

// ── node 环境无 WebGPU 全局枚举：取规范真值注入 ────────────────────────────────
const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;
const STAGE_COMPUTE = 4;
const BUF_COPY_DST = 0x08;
const BUF_INDEX = 0x10;
const BUF_VERTEX = 0x20;
const BUF_UNIFORM = 0x40;
const TEX_TEXTURE_BINDING = 0x04;

interface BufRec {
  label: string;
  size: number;
  usage: number;
  destroyed: boolean;
  destroy: ReturnType<typeof vi.fn>;
}
interface TexRec {
  label: string;
  desc: GPUTextureDescriptor;
  views: { label: string | undefined }[];
  destroy: ReturnType<typeof vi.fn>;
}
interface WriteRec {
  label: string;
  offset: number;
  bytes: number;
  view: ArrayBufferView;
}
interface PassRec {
  calls: string[];
  pipeline: unknown;
  bindGroups: unknown[];
  vertexBuffers: unknown[];
  indexBuffer: { buffer: unknown; format: GPUIndexFormat } | null;
  indexed: { indexCount: number; instanceCount?: number }[];
  draws: { vertexCount: number; instanceCount?: number }[];
}
interface MockHarness {
  ctx: Context;
  device: unknown;
  buffers: BufRec[];
  textures: TexRec[];
  writes: WriteRec[];
  samplers: { desc: GPUSamplerDescriptor; sampler: GPUSampler }[];
  modules: string[];
  bgls: { label: string | undefined; entries: GPUBindGroupLayoutEntry[] }[];
  bindGroups: { label: string | undefined; entries: GPUBindGroupEntry[] }[];
  pipelineLayouts: { label: string | undefined; groups: unknown[] }[];
  renderPipelines: GPURenderPipelineDescriptor[];
  encoder: GPUCommandEncoder;
  passes: PassRec[];
}

/** 记录型桩 device：buffer / texture / sampler / module / BGL / bind group / 管线 /
 *  render pass 全部留痕（含 setVertexBuffer / setIndexBuffer / draw / drawIndexed 实参）。 */
function makeHarness(): MockHarness {
  const h: MockHarness = {
    ctx: null as unknown as Context,
    device: null,
    buffers: [],
    textures: [],
    writes: [],
    samplers: [],
    modules: [],
    bgls: [],
    bindGroups: [],
    pipelineLayouts: [],
    renderPipelines: [],
    encoder: null as unknown as GPUCommandEncoder,
    passes: [],
  };
  const device = {
    createBuffer: (desc: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = {
        label: desc.label ?? '', size: desc.size, usage: desc.usage, destroyed: false,
        destroy: vi.fn(() => { b.destroyed = true; }),
      };
      h.buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (desc: GPUTextureDescriptor): GPUTexture => {
      const rec: TexRec = { label: desc.label ?? '', desc, views: [], destroy: vi.fn() };
      h.textures.push(rec);
      return {
        label: desc.label,
        createView: (v?: GPUTextureViewDescriptor) => {
          const view = { label: v?.label ?? `${desc.label}.View`, tex: rec };
          rec.views.push(view);
          return view as unknown as GPUTextureView;
        },
        destroy: rec.destroy,
      } as unknown as GPUTexture;
    },
    createSampler: (desc: GPUSamplerDescriptor): GPUSampler => {
      const sampler = { label: desc.label, ...desc } as unknown as GPUSampler;
      h.samplers.push({ desc, sampler });
      return sampler;
    },
    createShaderModule: (desc: GPUShaderModuleDescriptor): GPUShaderModule => {
      h.modules.push(desc.code as string);
      return { label: desc.label } as unknown as GPUShaderModule;
    },
    createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor): GPUBindGroupLayout => {
      const rec = { label: desc.label, entries: Array.from(desc.entries) };
      h.bgls.push(rec);
      return rec as unknown as GPUBindGroupLayout;
    },
    createPipelineLayout: (desc: GPUPipelineLayoutDescriptor): GPUPipelineLayout => {
      const rec = { label: desc.label, groups: desc.bindGroupLayouts as unknown[] };
      h.pipelineLayouts.push(rec);
      return { label: desc.label, getBindGroupLayout: (i: number) => rec.groups[i] } as unknown as GPUPipelineLayout;
    },
    createRenderPipeline: (desc: GPURenderPipelineDescriptor): GPURenderPipeline => {
      h.renderPipelines.push(desc);
      return { label: desc.label } as unknown as GPURenderPipeline;
    },
    createBindGroup: (desc: GPUBindGroupDescriptor): GPUBindGroup => {
      const rec = { label: desc.label, entries: Array.from(desc.entries) };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer: vi.fn((buffer: BufRec, offset: number, data: ArrayBufferView) => {
        const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
        h.writes.push({ label: buffer.label, offset, bytes: data.byteLength, view: new Uint8Array(bytes) });
      }),
    },
  };
  h.device = device;

  const newPass = (): PassRec => ({
    calls: [], pipeline: null, bindGroups: [], vertexBuffers: [], indexBuffer: null, indexed: [], draws: [],
  });
  const pass = (rec: PassRec): GPURenderPassEncoder => ({
    setPipeline: (p: unknown) => { rec.calls.push('setPipeline'); rec.pipeline = p; },
    setBindGroup: (_i: number, bg: unknown) => { rec.calls.push('setBindGroup'); rec.bindGroups.push(bg); },
    setVertexBuffer: (_slot: number, b: unknown) => { rec.calls.push('setVertexBuffer'); rec.vertexBuffers.push(b); },
    setIndexBuffer: (b: unknown, format: GPUIndexFormat) => { rec.calls.push('setIndexBuffer'); rec.indexBuffer = { buffer: b, format }; },
    draw: (n: number, inst?: number) => { rec.calls.push('draw'); rec.draws.push({ vertexCount: n, instanceCount: inst }); },
    drawIndexed: (n: number, inst?: number) => { rec.calls.push('drawIndexed'); rec.indexed.push({ indexCount: n, instanceCount: inst }); },
    end: () => { rec.calls.push('end'); },
  }) as unknown as GPURenderPassEncoder;
  h.encoder = {
    beginRenderPass: vi.fn((): GPURenderPassEncoder => {
      const rec = newPass();
      h.passes.push(rec);
      return pass(rec);
    }),
  } as unknown as GPUCommandEncoder;

  h.ctx = {
    initialized: true,
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 1920,
    drawingBufferHeight: 1080,
    writeBuffer: vi.fn(),
  } as unknown as Context;
  return h;
}

function buf(h: MockHarness, label: string): BufRec | undefined {
  const list = h.buffers.filter((b) => b.label === label);
  return list[list.length - 1];
}
function writes(h: MockHarness, label: string): WriteRec[] {
  return h.writes.filter((w) => w.label === label);
}
function lastWrite(h: MockHarness, label: string): WriteRec {
  const list = writes(h, label);
  return list[list.length - 1];
}
function f32(w: WriteRec): Float32Array {
  return new Float32Array(w.view.buffer, w.view.byteOffset, w.bytes / 4);
}
function u16(w: WriteRec): Uint16Array {
  return new Uint16Array(w.view.buffer, w.view.byteOffset, w.bytes / 2);
}
function fakeCamera(values?: Float32Array): Camera {
  const v = values ?? Float32Array.from({ length: 16 }, (_, i) => (i + 0.5) / 16);
  const proj = new Float32Array(16);
  proj[0] = 1.2; proj[5] = 2.0; proj[10] = -1.01; proj[14] = 0.02; proj[15] = 1;
  return {
    viewProjectionMatrix: { values: v },
    projectionMatrix: { values: proj },
    position: { x: 0.5, y: 0.25, z: 0.8333333333333334 },
  } as unknown as Camera;
}

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: TEX_TEXTURE_BINDING, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: STAGE_VERTEX, FRAGMENT: STAGE_FRAGMENT, COMPUTE: STAGE_COMPUTE };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: BUF_COPY_DST, INDEX: BUF_INDEX, VERTEX: BUF_VERTEX, UNIFORM: BUF_UNIFORM, STORAGE: 0x80, INDIRECT: 0x100, QUERY_RESOLVE: 0x200 };
});

// ── 1. PointBatchGeometry ────────────────────────────────────────────────────

describe('PointBatchGeometry：buffer 布局 / quad instancing / 增量 / 动态更新', () => {
  it('共享 quad 顶点缓冲 = 6 个角点（48 B）、索引缓冲 = 6 个 uint16 恒等索引、execute 走 drawIndexed(6, count)', () => {
    const h = makeHarness();
    const batch = new PointBatchGeometry(h.ctx, { capacity: 4 });
    batch.prepare();
    const quad = buf(h, 'PointBatchGeometry.Quad')!;
    expect(quad.size).toBe(POINT_BATCH_QUAD_VERTICES * 2 * 4);
    expect(quad.usage! & BUF_VERTEX).toBeTruthy();
    const corners = f32(writes(h, 'PointBatchGeometry.Quad')[0]);
    expect(Array.from(corners)).toEqual([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]);
    const index = buf(h, 'PointBatchGeometry.Indices')!;
    expect(index.size).toBe(12);
    expect(index.usage! & BUF_INDEX).toBeTruthy();
    expect(Array.from(u16(writes(h, 'PointBatchGeometry.Indices')[0]))).toEqual([0, 1, 2, 3, 4, 5]);

    batch.addPoints([0.1, 0.2, 0.3, 0.2, 0.3, 0.4], [1, 0, 0, 1, 0, 1, 0, 1], 2);
    batch.updateCamera(fakeCamera());
    batch.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.passes).toHaveLength(1);
    const pass = h.passes[0];
    expect(pass.calls).toEqual(['setPipeline', 'setBindGroup', 'setVertexBuffer', 'setVertexBuffer', 'setIndexBuffer', 'drawIndexed', 'end']);
    expect(pass.vertexBuffers).toEqual([quad, buf(h, 'PointBatchGeometry.Instances')]);
    expect(pass.indexBuffer).toEqual({ buffer: index, format: 'uint16' });
    expect(pass.indexed).toEqual([{ indexCount: POINT_BATCH_QUAD_VERTICES, instanceCount: 2 }]);
    expect(pass.bindGroups[0]).toBe(h.bindGroups.find((b) => b.label === 'PointBatchGeometry.BindGroup'));
    batch.destroy();
  });

  it('实例布局：步长 28 B（7 个 32 位字）、stepMode instance、center float32x3 @0 / sizePx float32 @12 / color uint32 @16 / pickId uint32 @20', () => {
    const h = makeHarness();
    const batch = new PointBatchGeometry(h.ctx, { capacity: 8 });
    batch.prepare();
    const vb = Array.from((h.renderPipelines[0].vertex as GPUVertexState).buffers!);
    expect(vb).toHaveLength(2);
    expect(vb[0]!.arrayStride).toBe(8);
    expect(vb[0]!.stepMode).toBeUndefined();
    expect(vb[0]!.attributes).toEqual([{ shaderLocation: 0, offset: 0, format: 'float32x2' }]);
    expect(vb[1]!.arrayStride).toBe(POINT_BATCH_INSTANCE_BYTES);
    expect(POINT_BATCH_INSTANCE_BYTES).toBe(POINT_BATCH_WORDS_PER_INSTANCE * 4);
    expect(POINT_BATCH_WORDS_PER_INSTANCE).toBe(7);
    expect(vb[1]!.stepMode).toBe('instance');
    expect(vb[1]!.attributes).toEqual([
      { shaderLocation: 1, offset: 0, format: 'float32x3' },
      { shaderLocation: 2, offset: 12, format: 'float32' },
      { shaderLocation: 3, offset: 16, format: 'uint32' },
      { shaderLocation: 4, offset: 20, format: 'uint32' },
    ]);
    const inst = buf(h, 'PointBatchGeometry.Instances')!;
    expect(inst.size).toBe(8 * POINT_BATCH_INSTANCE_BYTES);
    expect(inst.usage! & BUF_VERTEX).toBeTruthy();
    expect(inst.usage! & BUF_COPY_DST).toBeTruthy();
    // alpha 混合 + 无剔除 + 无深度附件
    const pipe = h.renderPipelines[0];
    const target = Array.from((pipe.fragment as GPUFragmentState).targets!)[0]!;
    expect(target.blend!.color).toEqual({ srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    expect(pipe.primitive).toEqual({ topology: 'triangle-list', cullMode: 'none' });
    expect(pipe.depthStencil).toBeUndefined();
    expect(h.modules).toContain(POINT_BATCH_WGSL);
    batch.destroy();
  });

  it('容量自动增长（×2）且已有记录重传；count / capacity / records 布局正确', () => {
    const h = makeHarness();
    const batch = new PointBatchGeometry(h.ctx, { capacity: 4 });
    expect(batch.capacity).toBe(4);
    expect(batch.count).toBe(0);
    expect(batch.records.length).toBe(4 * 7);
    batch.prepare();
    const inst0 = buf(h, 'PointBatchGeometry.Instances')!;
    const first = batch.addPoints([1, 2, 3], [0.1, 0.2, 0.3, 0.4], 3, [77]);
    expect(first).toBe(0);
    expect(batch.count).toBe(1);
    // 超出容量 → ×2 增长到 16（4 → 8 → 16 容纳 6 个）
    batch.addPoints(new Array(5 * 3).fill(0.5), new Array(5 * 4).fill(1), 2);
    expect(batch.capacity).toBe(16);
    expect(batch.count).toBe(6);
    expect(inst0.destroyed).toBe(true);
    const inst1 = buf(h, 'PointBatchGeometry.Instances')!;
    expect(inst1.size).toBe(16 * 28);
    // 增长时整段重传已有记录（第 3 次），再传新增段
    const instWrites = writes(h, 'PointBatchGeometry.Instances');
    expect(instWrites.map((w) => [w.offset, w.bytes])).toEqual([[0, 28], [0, 28], [28, 140]]);
    const r = batch.records;
    expect(Array.from(r.subarray(0, 4))).toEqual([1, 2, 3, 3]);
    const u32 = new Uint32Array(r.buffer, r.byteOffset, r.length);
    expect(u32[4]).toBe(packPointColor(0.1, 0.2, 0.3, 0.4));
    expect(u32[5]).toBe(77);                              // pickId 以 u32 存（按 f32 读是 1e-43 的非规格数）
    expect(u32[6]).toBe(0);                               // 填充字
    expect(r[7]).toBe(0.5);
    expect(r[10]).toBe(2);
    expect(u32[11]).toBe(packPointColor(1, 1, 1, 1));
    // setCapacity 不缩容；精确增长
    batch.setCapacity(2);
    expect(batch.capacity).toBe(16);
    batch.setCapacity(40);
    expect(batch.capacity).toBe(40);
    expect(() => batch.setCapacity(0)).toThrow(/≥ 1/);
    expect(() => batch.setCapacity(2.5)).toThrow(/整数/);
    batch.destroy();
  });

  it('setPoints 整段写入 + setCount 截取；updatePositions 只重传该段（28 B × n）', () => {
    const h = makeHarness();
    const batch = new PointBatchGeometry(h.ctx, { capacity: 16 });
    const records = new Float32Array(5 * 7);
    const recU32 = new Uint32Array(records.buffer);
    for (let i = 0; i < 5; i++) {
      records[i * 7] = 0.1 * i;
      records[i * 7 + 1] = 0.2;
      records[i * 7 + 2] = 0.3;
      records[i * 7 + 3] = 4;
      recU32[i * 7 + 4] = packPointColor(0, 1, 0, 0.5);
    }
    expect(batch.setPoints(records.subarray(0, 3 * 7), 0)).toBe(3);
    expect(batch.count).toBe(3);
    expect(batch.setPoints(records.subarray(21, 35), 3)).toBe(2);
    expect(batch.count).toBe(5);
    const w = writes(h, 'PointBatchGeometry.Instances');
    expect(w.map((x) => [x.offset, x.bytes])).toEqual([[0, 84], [84, 56]]);
    expect(() => batch.setPoints([1, 2, 3])).toThrow(/至少含一条记录/);
    expect(() => batch.setPoints(new Array(7).fill(Number.NaN))).toThrow(/有限数/);
    expect(() => batch.setPoints(new Array(7).fill(0), -1)).toThrow(/offset/);

    const writtenBefore = writes(h, 'PointBatchGeometry.Instances').length;
    batch.updatePositions([7, 8, 9, 10, 11, 12], 1);
    const r = batch.records;
    expect(Array.from(r.subarray(7, 10))).toEqual([7, 8, 9]);
    expect(Array.from(r.subarray(14, 17))).toEqual([10, 11, 12]);
    expect(r[10]).toBe(4);                        // sizePx 保持
    expect(new Uint32Array(r.buffer)[18]).toBe(packPointColor(0, 1, 0, 0.5)); // 第 2 条记录的颜色保持
    const up = writes(h, 'PointBatchGeometry.Instances').slice(writtenBefore);
    expect(up).toHaveLength(1);
    expect([up[0].offset, up[0].bytes]).toEqual([28, 56]);
    // 截取前 2 个：之后的动态更新范围以 count 为限
    batch.setCount(2);
    expect(batch.count).toBe(2);
    expect(() => batch.setCount(17)).toThrow(/\[0, 16\]/);
    expect(() => batch.updatePositions([1, 2, 3], 2)).toThrow(/超出已有点数/);
    expect(() => batch.updatePositions([1, 2, Number.NaN])).toThrow(/有限数/);
    batch.clear();
    expect(batch.count).toBe(0);
    batch.destroy();
  });

  it('addPoints：非法入参抛错且不改状态；sizes 可为标量；colors 可为打包 u32', () => {
    const h = makeHarness();
    const batch = new PointBatchGeometry(h.ctx, { capacity: 4 });
    const two = [1, 2, 3, 4, 5, 6];
    const twoRgba = [1, 1, 1, 1, 1, 1, 1, 1];
    expect(() => batch.addPoints([1, 2], [1, 1, 1, 1])).toThrow(/至少含一个点/);
    expect(() => batch.addPoints([1, 2, 3], [1, 1, 1])).toThrow(/colors 须为每点 4 个/);
    expect(() => batch.addPoints(two, twoRgba, [1])).toThrow(/sizes 至少/);
    expect(() => batch.addPoints(two, twoRgba, 2, [1])).toThrow(/pickIds 至少/);
    expect(() => batch.addPoints([1, 2, Number.POSITIVE_INFINITY], [1, 1, 1, 1])).toThrow(/有限数/);
    expect(() => batch.addPoints([1, 2, 3], [1, 1, 1, Number.NaN])).toThrow(/有限数/);
    expect(() => batch.addPoints([1, 2, 3], [1, 1, 1, 1], [Number.NaN])).toThrow(/有限数/);
    expect(() => batch.addPoints([1, 2, 3], [1, 1, 1, 1], -1)).toThrow(/有限数/);
    expect(batch.count).toBe(0);
    expect(h.writes.filter((w) => w.label === 'PointBatchGeometry.Instances')).toHaveLength(0);
    // 标量尺寸 + 打包颜色
    batch.addPoints([1, 2, 3, 4, 5, 6], [packPointColor(1, 0, 0, 1), packPointColor(0, 0, 1, 1)], 5);
    expect(batch.count).toBe(2);
    const u32 = new Uint32Array(batch.records.buffer, batch.records.byteOffset, batch.records.length);
    expect(u32[4]).toBe(packPointColor(1, 0, 0, 1));
    expect(u32[11]).toBe(packPointColor(0, 0, 1, 1));
    expect(batch.records[3]).toBe(5);
    expect(batch.records[10]).toBe(5);
    // 缺省尺寸 3
    batch.addPoints([1, 2, 3], [1, 1, 1, 1]);
    expect(batch.records[17]).toBe(3);
    batch.destroy();
  });

  it('颜色打包：r | g<<8 | b<<16 | a<<24（低 8 位 = r，与 unpack4x8unorm 同序）、越界钳住、往返 8 位一致', () => {
    expect(packPointColor(1, 0, 0, 1)).toBe(0xff0000ff);
    expect(packPointColor(0, 1, 0, 1)).toBe(0xff00ff00);
    expect(packPointColor(0, 0, 1, 1)).toBe(0xffff0000);
    expect(packPointColor(1, 1, 1, 0)).toBe(0x00ffffff >>> 0);
    expect(packPointColor(2, -1, 0.5, 1)).toBe(packPointColor(1, 0, 0.5, 1));
    expect(packPointColor(0.5, 0.25, 0.75, 0.125)).toBe(((128) | (64 << 8) | (191 << 16) | (32 << 24)) >>> 0);
    for (const [r, g, b, a] of [[1, 0, 0, 1], [0.2, 0.4, 0.6, 0.8], [0, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]]) {
      const [ur, ug, ub, ua] = unpackPointColor(packPointColor(r, g, b, a));
      expect(Math.abs(ur - r)).toBeLessThanOrEqual(1 / 510);
      expect(Math.abs(ug - g)).toBeLessThanOrEqual(1 / 510);
      expect(Math.abs(ub - b)).toBeLessThanOrEqual(1 / 510);
      expect(Math.abs(ua - a)).toBeLessThanOrEqual(1 / 510);
    }
    expect(() => packPointColor(Number.NaN, 0, 0, 1)).toThrow(/有限数/);
  });

  it('尺寸衰减：sizePx = clamp(basePx · refDist / dist, min, max)，关于距离单调不增', () => {
    expect(pointSizePx(3, 4e6, 4e6, 1, 8)).toBe(3);          // 参考距离处 = basePx
    expect(pointSizePx(3, 8e6, 4e6, 1, 8)).toBe(1.5);        // 远一倍 → 一半
    expect(pointSizePx(3, 2e6, 4e6, 1, 8)).toBe(6);          // 近一倍 → 两倍
    expect(pointSizePx(3, 1e9, 4e6, 1, 8)).toBe(1);          // 下限
    expect(pointSizePx(3, 1, 4e6, 1, 8)).toBe(8);            // 上限
    let prev = Number.POSITIVE_INFINITY;
    for (const d of [1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 1e8]) {
      const s = pointSizePx(3, d, 4e6, 0, 1e9);
      expect(s).toBeLessThanOrEqual(prev);
      prev = s;
    }
    expect(prev).toBeCloseTo(3 * 4e6 / 1e8, 12);
    expect(() => pointSizePx(3, 0, 4e6, 1, 8)).toThrow(/正有限数/);
    expect(() => pointSizePx(3, 1e6, Number.NaN, 1, 8)).toThrow(/正有限数/);
    expect(() => pointSizePx(Number.NaN, 1e6, 4e6, 1, 8)).toThrow(/有限数/);
  });

  it('execute：UBO = viewProj(16) + camPos(4) + viewport(w, h, 2/w, 2/h) + params(refDist/EARTH_SCALE, minPx, maxPx, opacity)；无相机 / 0 点 / show=false 不画', () => {
    const h = makeHarness();
    const batch = new PointBatchGeometry(h.ctx, { capacity: 4, refDistM: 6_378_137, minPx: 1.5, maxPx: 6, opacity: 0.7 });
    batch.addPoints([0.1, 0.2, 0.3], [1, 1, 1, 1], 2);
    const target = {} as GPUTextureView;
    batch.execute(h.encoder, target, 0);                  // 无相机：资源已建但不画
    expect(h.passes).toHaveLength(0);
    expect(buf(h, 'PointBatchGeometry.Uniforms')!.size).toBe(POINT_BATCH_UNIFORM_BYTES);
    expect(POINT_BATCH_UNIFORM_BYTES).toBe(112);

    const cam = fakeCamera();
    batch.updateCamera(cam);
    batch.execute(h.encoder, target, 1);
    expect(h.passes).toHaveLength(1);
    const u = f32(lastWrite(h, 'PointBatchGeometry.Uniforms'));
    expect(u.length).toBe(28);
    expect(Array.from(u.subarray(0, 16))).toEqual(Array.from(cam.viewProjectionMatrix.values));
    expect(Array.from(u.subarray(16, 20))).toEqual([0.5, 0.25, Math.fround(0.8333333333333334), 1]);
    expect(Array.from(u.subarray(20, 24))).toEqual([1920, 1080, Math.fround(2 / 1920), Math.fround(2 / 1080)]);
    expect(Array.from(u.subarray(24, 28))).toEqual([1, 1.5, 6, Math.fround(0.7)]);  // refDist = EARTH_SCALE / EARTH_SCALE
    expect(h.passes[0].indexed).toEqual([{ indexCount: 6, instanceCount: 1 }]);

    // 公共字段改动即时生效
    batch.refDistM = 2 * ES;
    batch.opacity = 0.25;
    batch.execute(h.encoder, target, 2);
    const u2 = f32(lastWrite(h, 'PointBatchGeometry.Uniforms'));
    expect(Array.from(u2.subarray(24, 28))).toEqual([2, 1.5, 6, 0.25]);

    batch.show = false;
    batch.execute(h.encoder, target, 3);
    expect(h.passes).toHaveLength(2);                      // show=false 不画
    batch.show = true;
    batch.clear();
    batch.execute(h.encoder, target, 4);
    expect(h.passes).toHaveLength(2);                      // 0 点不画
    batch.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
    expect(() => batch.destroy()).not.toThrow();
  });

  it('setTargetFormat 只重建管线；无 GPU 构造 prepare / execute / destroy 不抛；setSizeAttenuation 校验', () => {
    const h = makeHarness();
    const batch = new PointBatchGeometry(h.ctx, { capacity: 4 });
    batch.prepare();
    expect(h.renderPipelines).toHaveLength(1);
    const bgCount = h.bindGroups.length;
    const bglCount = h.bgls.length;
    const bufCount = h.buffers.length;
    batch.setTargetFormat('rgba16float');
    batch.prepare();
    expect(h.renderPipelines).toHaveLength(2);
    expect(Array.from((h.renderPipelines[1].fragment as GPUFragmentState).targets!)[0]!.format).toBe('rgba16float');
    expect(h.bindGroups.length).toBe(bgCount);
    expect(h.bgls.length).toBe(bglCount);
    expect(h.buffers.length).toBe(bufCount);
    batch.setTargetFormat('rgba16float');
    batch.prepare();
    expect(h.renderPipelines).toHaveLength(2);            // 同格式幂等
    batch.setSizeAttenuation(1000, 2, 4);
    expect([batch.refDistM, batch.minPx, batch.maxPx]).toEqual([1000, 2, 4]);
    expect(() => batch.setSizeAttenuation(0, 2, 4)).toThrow(/refDistM/);
    expect(() => batch.setSizeAttenuation(1000, 4, 2)).toThrow(/maxPx/);
    expect([batch.refDistM, batch.minPx, batch.maxPx]).toEqual([1000, 2, 4]);
    expect(() => new PointBatchGeometry(h.ctx, { capacity: 0 })).toThrow(/capacity/);
    expect(() => new PointBatchGeometry(h.ctx, { opacity: 2 })).toThrow(/opacity/);
    batch.destroy();

    const noGpu = new PointBatchGeometry(null, { capacity: 2 });
    expect(noGpu.addPoints([1, 2, 3], [1, 1, 1, 1])).toBe(0);
    expect(() => noGpu.prepare()).not.toThrow();
    expect(() => noGpu.updateCamera(fakeCamera())).not.toThrow();
    expect(() => noGpu.execute(h.encoder, {} as GPUTextureView, 0)).not.toThrow();
    expect(h.passes).toHaveLength(0);
    expect(() => noGpu.destroy()).not.toThrow();
  });

  it('WGSL：quad instancing 标记、unpack4x8unorm 解色、地平线剔除、像素 → NDC 偏移乘 clip.w；uniform struct 全 vec4 两种对齐规则下一致', () => {
    expect(POINT_BATCH_WGSL).toContain('quad instancing');
    expect(POINT_BATCH_WGSL).toContain('unpack4x8unorm(inst.color)');
    expect(POINT_BATCH_WGSL).toContain('@location(3) color  : u32');
    expect(POINT_BATCH_WGSL).toContain('@group(0) @binding(0) var<uniform> pb : PointBatchUniforms;');
    expect(POINT_BATCH_WGSL).toContain('dot(inst.center, pb.camPos.xyz) <= dot(inst.center, inst.center)');
    expect(POINT_BATCH_WGSL).toContain('clip.xy + q.corner * sizePx * pb.viewport.zw * clip.w');
    expect(POINT_BATCH_WGSL).toContain('clamp(inst.sizePx * pb.params.x / dist, pb.params.y, pb.params.z)');
    expect(POINT_BATCH_WGSL).not.toContain('point-list');  // 不依赖 maxPointSize
    const defs = collectWgslDefs(blankWgslComments(POINT_BATCH_WGSL));
    const def = structDef(defs, 'PointBatchUniforms');
    const sens = ruleSensitivity(def, defs);
    expect(isRuleSensitive(sens), 'PointBatchUniforms 规则敏感').toBe(false);
    expect(sens.layouts.current.size).toBe(POINT_BATCH_UNIFORM_BYTES);
    expect(sens.layouts.current.offsets).toEqual({ viewProj: 0, camPos: 64, viewport: 80, params: 96 });
  });
});

// ── 2. OutlineHaloPass ───────────────────────────────────────────────────────

describe('OutlineHaloPass：结构熵描边（GBuffer 深度 / 法线）', () => {
  function fakeGbuffer() {
    const normalView = { label: 'GBuffer.Normal' } as GPUTextureView;
    const depthView = { label: 'GBuffer.Depth' } as GPUTextureView;
    const gb = { textures: { normalView, depthView } };
    return { gb, normalView, depthView };
  }

  it('WGSL：含熵函数 computeStructureEntropy / log2、边缘阈值 uniform、@binding(1) 法线纹理、@binding(2) 深度纹理、uv→NDC 竖直翻转；uniform 布局稳定', () => {
    expect(OUTLINE_HALO_WGSL).toContain('fn computeStructureEntropy(');
    expect(OUTLINE_HALO_WGSL).toContain('log2(p)');
    expect(OUTLINE_HALO_WGSL).toContain('@group(0) @binding(0) var<uniform> outlineParams : OutlineParams;');
    expect(OUTLINE_HALO_WGSL).toContain('@group(0) @binding(1) var outlineNormalTex : texture_2d<f32>;');
    expect(OUTLINE_HALO_WGSL).toContain('@group(0) @binding(2) var outlineDepthTex : texture_depth_2d;');
    expect(OUTLINE_HALO_WGSL).toContain('@group(0) @binding(3) var outlineSampler : sampler;');
    expect(OUTLINE_HALO_WGSL).toContain('1.0 - uvs[vid].y * 2.0');          // 全屏 uv→NDC 翻转
    // TAA 抖动感知（2026-12-09）：深度/法线采样从像素网格还原到「未抖动内容坐标」——
    // 深度改走 sampleDepthAt 的 2×2 双线性，法线 uv 改由 content（= fragCoord.xy − j）计算；
    // 旧文本断言（textureLoad(..., px, 0) / texelUv(q)）随本次行为更新。
    expect(OUTLINE_HALO_WGSL).toContain('fn sampleDepthAt(g: vec2<f32>) -> f32 {');
    expect(OUTLINE_HALO_WGSL).toContain('textureLoad(outlineDepthTex, clamp(i0, lo, hi), 0)');
    expect(OUTLINE_HALO_WGSL).toContain('textureSampleLevel(outlineNormalTex, outlineSampler, (content + delta) * outlineParams.screen.zw, 0.0)');
    expect(OUTLINE_HALO_WGSL).not.toContain('texelUv');                              // 旧整数像素 uv 辅助已删除
    expect(OUTLINE_HALO_WGSL).not.toContain('textureSampleLevel(outlineDepthTex'); // 不对深度做采样器采样
    expect(OUTLINE_HALO_WGSL).toContain('let depthT = max(outlineParams.edges.x, 1e-6);');
    expect(OUTLINE_HALO_WGSL).toContain('smoothstep(depthT, depthT * 2.0, sobelRel)');
    expect(OUTLINE_HALO_WGSL).toContain('let normalT = max(outlineParams.edges.y, 1e-6);');
    expect(OUTLINE_HALO_WGSL).toContain('smoothstep(normalT, normalT * 2.0, normalMax)');
    expect(OUTLINE_HALO_WGSL).toContain('outlineParams.halo.x + outlineParams.halo.y * (entropy / 3.0)');
    const defs = collectWgslDefs(blankWgslComments(OUTLINE_HALO_WGSL));
    const sens = ruleSensitivity(structDef(defs, 'OutlineParams'), defs);
    expect(isRuleSensitive(sens), 'OutlineParams 规则敏感').toBe(false);
    expect(sens.layouts.current.size).toBe(OUTLINE_HALO_UNIFORM_BYTES);
    expect(sens.layouts.current.offsets).toEqual({ edges: 0, halo: 16, color: 32, screen: 48, proj: 64 });
  });

  it('BGL：@0 uniform / @1 float 纹理 / @2 depth 纹理 / @3 filtering 采样器；1×1 占位 = rgba16float + depth32float（深度绑定只接受深度格式）', () => {
    const h = makeHarness();
    const outline = new OutlineHaloPass(h.ctx);
    outline.prepare();
    const bgl = h.bgls.find((b) => b.label === 'OutlineHaloPass.BGL')!;
    expect(bgl.entries.map((e) => e.binding)).toEqual([0, 1, 2, 3]);
    expect(bgl.entries[0].buffer).toEqual({ type: 'uniform' });
    expect(bgl.entries[0].visibility! & STAGE_FRAGMENT).toBeTruthy();
    expect(bgl.entries[1].texture).toEqual({ sampleType: 'float' });
    expect(bgl.entries[2].texture).toEqual({ sampleType: 'depth' });
    expect(bgl.entries[3].sampler).toEqual({ type: 'filtering' });
    const pn = h.textures.find((t) => t.label === 'OutlineHaloPass.PlaceholderNormal')!;
    const pd = h.textures.find((t) => t.label === 'OutlineHaloPass.PlaceholderDepth')!;
    expect(pn.desc.format).toBe('rgba16float');
    expect(Array.from(pn.desc.size as Iterable<number>)).toEqual([1, 1, 1]);
    expect(pd.desc.format).toBe('depth32float');
    expect(Array.from(pd.desc.size as Iterable<number>)).toEqual([1, 1, 1]);
    for (const t of [pn, pd]) expect(t.desc.usage! & TEX_TEXTURE_BINDING).toBeTruthy();
    expect(h.samplers[0].desc).toMatchObject({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    const bg = h.bindGroups.find((b) => b.label === 'OutlineHaloPass.PlaceholderBindGroup')!;
    expect(bg.entries.map((e) => e.binding)).toEqual([0, 1, 2, 3]);
    expect(bg.entries[3].resource).toBe(h.samplers[0].sampler);
    expect(buf(h, 'OutlineHaloPass.Uniforms')!.size).toBe(OUTLINE_HALO_UNIFORM_BYTES);
    const pipe = h.renderPipelines[0];
    expect(Array.from((pipe.fragment as GPUFragmentState).targets!)[0]!.blend!.color)
      .toEqual({ srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' });   // 预乘 alpha
    expect((pipe.vertex as GPUVertexState).buffers).toBeUndefined();                          // 全屏三角形
    outline.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
    expect(h.textures.every((t) => t.destroy.mock.calls.length === 1)).toBe(true);
  });

  it('execute 无纹理：挂占位 bind group、不开 render pass、不抛；有 GBuffer 视图才画 draw(3)；视图身份变化才重建 bind group', () => {
    const h = makeHarness();
    const outline = new OutlineHaloPass(h.ctx, { intensity: 2 });
    const target = {} as GPUTextureView;
    outline.updateCamera(fakeCamera());
    outline.execute(h.encoder, target, 0);                 // 未设来源
    expect(h.passes).toHaveLength(0);
    expect(h.bindGroups.map((b) => b.label)).toEqual(['OutlineHaloPass.PlaceholderBindGroup']);
    expect(outline.hasSource).toBe(false);
    expect(() => outline.execute(h.encoder, target, 0)).not.toThrow();

    // textures 缺 depthView 的来源：仍早退
    outline.setGbuffer({ textures: { normalView: {} as GPUTextureView, depthView: null as unknown as GPUTextureView } });
    outline.execute(h.encoder, target, 0);
    expect(h.passes).toHaveLength(0);

    const { gb, normalView, depthView } = fakeGbuffer();
    outline.setGbuffer(gb);
    expect(outline.hasSource).toBe(true);
    outline.execute(h.encoder, target, 1);
    expect(h.passes).toHaveLength(1);
    expect(h.passes[0].draws).toEqual([{ vertexCount: 3, instanceCount: undefined }]);
    expect(h.passes[0].calls).toEqual(['setPipeline', 'setBindGroup', 'draw', 'end']);
    const bg = h.bindGroups.find((b) => b.label === 'OutlineHaloPass.BindGroup')!;
    expect(h.passes[0].bindGroups[0]).toBe(bg);
    expect(bg.entries.map((e) => e.binding)).toEqual([0, 1, 2, 3]);
    expect(bg.entries[1].resource).toBe(normalView);
    expect(bg.entries[2].resource).toBe(depthView);
    expect(bg.entries[3].resource).toBe(h.samplers[0].sampler);

    const bgCount = h.bindGroups.length;
    outline.execute(h.encoder, target, 2);
    expect(h.bindGroups.length).toBe(bgCount);              // 同一视图：不重建
    const normalView2 = { label: 'GBuffer.Normal#2' } as GPUTextureView;
    gb.textures.normalView = normalView2;                   // 模拟 resize 重建 GBuffer
    outline.execute(h.encoder, target, 3);
    expect(h.bindGroups.length).toBe(bgCount + 1);
    expect(h.bindGroups[h.bindGroups.length - 1].entries[1].resource).toBe(normalView2);

    outline.setGbuffer(null);
    outline.execute(h.encoder, target, 4);
    expect(h.passes).toHaveLength(3);                        // 回到早退
    // 显式视图优先；摘除后回落到 gbuffer
    const explicit = { label: 'explicit.normal' } as GPUTextureView;
    outline.setSources(explicit, depthView);
    expect(outline.hasSource).toBe(true);
    outline.execute(h.encoder, target, 5);
    expect(h.bindGroups[h.bindGroups.length - 1].entries[1].resource).toBe(explicit);
    outline.show = false;
    outline.execute(h.encoder, target, 6);
    expect(h.passes).toHaveLength(4);
    outline.destroy();
  });

  it('execute UBO：edges(depthThreshold, normalThreshold, radiusPx, intensity) + halo(base, weight) + color + screen(w, h, 1/w, 1/h) + proj(A=proj[10], B=proj[14])', () => {
    const h = makeHarness();
    const outline = new OutlineHaloPass(h.ctx, {
      color: [0.1, 0.9, 0.2], alpha: 0.6, intensity: 1.5, depthThreshold: 0.05,
      normalThreshold: 0.4, radiusPx: 2, baseHalo: 0.3, entropyWeight: 0.7,
    });
    outline.setSources({} as GPUTextureView, {} as GPUTextureView);
    const cam = fakeCamera();
    outline.updateCamera(cam);
    outline.execute(h.encoder, {} as GPUTextureView, 0);
    const u = f32(lastWrite(h, 'OutlineHaloPass.Uniforms'));
    expect(u.length).toBe(20);
    expect(Array.from(u.subarray(0, 4))).toEqual([0.05, 0.4, 2, 1.5].map((v) => Math.fround(v)));
    expect(Array.from(u.subarray(4, 8))).toEqual([Math.fround(0.3), Math.fround(0.7), 0, 0]);
    expect(Array.from(u.subarray(8, 12))).toEqual([0.1, 0.9, 0.2, 0.6].map((v) => Math.fround(v)));
    expect(Array.from(u.subarray(12, 16))).toEqual([1920, 1080, Math.fround(1 / 1920), Math.fround(1 / 1080)]);
    expect(Array.from(u.subarray(16, 20))).toEqual([Math.fround(-1.01), Math.fround(0.02), 0, 0]);   // proj[10] / proj[14]（f32）
    // 无相机：退化投影 A=-1, B=1
    const h2 = makeHarness();
    const o2 = new OutlineHaloPass(h2.ctx);
    o2.setSources({} as GPUTextureView, {} as GPUTextureView);
    o2.execute(h2.encoder, {} as GPUTextureView, 0);
    expect(Array.from(f32(lastWrite(h2, 'OutlineHaloPass.Uniforms')).subarray(16, 18))).toEqual([-1, 1]);
    expect(() => new OutlineHaloPass(h.ctx, { intensity: -1 })).toThrow(/intensity/);
    expect(() => new OutlineHaloPass(h.ctx, { radiusPx: 0 })).toThrow(/radiusPx/);
    expect(() => new OutlineHaloPass(h.ctx, { color: [1, Number.NaN, 0] as [number, number, number] })).toThrow(/color/);
    // setTargetFormat 只重建管线
    const pipes = h.renderPipelines.length;
    const bgs = h.bindGroups.length;
    outline.setTargetFormat('rgba16float');
    outline.prepare();
    expect(h.renderPipelines.length).toBe(pipes + 1);
    expect(Array.from((h.renderPipelines[pipes].fragment as GPUFragmentState).targets!)[0]!.format).toBe('rgba16float');
    expect(h.bindGroups.length).toBe(bgs);
    // 无 GPU 不抛
    const noGpu = new OutlineHaloPass(null);
    expect(() => noGpu.prepare()).not.toThrow();
    expect(() => noGpu.execute(h.encoder, {} as GPUTextureView, 0)).not.toThrow();
    expect(() => noGpu.destroy()).not.toThrow();
    outline.destroy();
    o2.destroy();
  });

  it('CPU 熵参考：单一朝向 0、两 bin 均分 1 bit、8 个八分体；normalOctantBin 编码；非法计数抛错', () => {
    expect(OUTLINE_ENTROPY_BINS).toBe(8);
    expect(normalOctantBin(1, 0, 0)).toBe(4);
    expect(normalOctantBin(-1, 0, 0)).toBe(0);
    expect(normalOctantBin(0, 1, 0)).toBe(2);
    expect(normalOctantBin(0, 0, 1)).toBe(1);
    expect(normalOctantBin(1, 1, 1)).toBe(7);
    expect(normalOctantBin(-1, -1, -1)).toBe(0);
    const flat = new Array<number>(27);
    for (let i = 0; i < 9; i++) { flat[i * 3] = 0; flat[i * 3 + 1] = 0; flat[i * 3 + 2] = 1; }
    expect(computeStructureEntropy(flat)).toBe(0);
    // 两 bin 均分 1 bit：4 个 +x、4 个 −x、1 个零法线（不计入）
    const half = new Array<number>(27).fill(0);
    for (let i = 0; i < 8; i++) half[i * 3] = i < 4 ? 1 : -1;
    expect(computeStructureEntropy(half)).toBeCloseTo(1, 12);
    const all = new Array<number>(27);
    const oct = [[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, -1], [1, 1, 1]];
    oct.forEach((v, i) => { all[i * 3] = v[0]; all[i * 3 + 1] = v[1]; all[i * 3 + 2] = v[2]; });
    expect(computeStructureEntropy(all)).toBeCloseTo(-(2 / 9) * Math.log2(2 / 9) - 7 * (1 / 9) * Math.log2(1 / 9), 12);
    expect(computeStructureEntropy(all)).toBeGreaterThan(2.9);
    // 零法线（unlit / 背景）不计入：4 个 +x 与 5 个零 → 0
    const partial = new Array<number>(27).fill(0);
    for (let i = 0; i < 4; i++) partial[i * 3] = 1;
    expect(computeStructureEntropy(partial)).toBe(0);
    expect(shannonEntropyBits([0, 0, 0])).toBe(0);
    expect(shannonEntropyBits([1, 1, 2, 0])).toBeCloseTo(1.5, 12);
    expect(() => shannonEntropyBits([1, -1])).toThrow(/≥ 0/);
    expect(() => computeStructureEntropy([1, 2, 3])).toThrow(/27/);
    expect(() => computeStructureEntropy(new Array(27).fill(Number.NaN))).toThrow(/非有限数/);
  });

  it('TAA 抖动感知：halo.zw 承载 (jx, jy)；全部 G-Buffer 采样走未抖动内容坐标；深度 2×2 双线性', () => {
    expect(OUTLINE_HALO_WGSL).toContain('zw = 本帧 TAA 抖动 (jx, jy)');
    expect(OUTLINE_HALO_WGSL).toContain('let jitter = outlineParams.halo.zw;');
    expect(OUTLINE_HALO_WGSL).toContain('let content = in.pos.xy - jitter;');
    expect(OUTLINE_HALO_WGSL).toContain('let dC = sampleDepthAt(content - vec2<f32>(0.5));');
    expect(OUTLINE_HALO_WGSL).toContain('let dQ = sampleDepthAt(content - vec2<f32>(0.5) + delta);');
    expect(OUTLINE_HALO_WGSL).toContain('fn computeStructureEntropy(content: vec2<f32>, stepPx: i32) -> f32 {');
    expect(OUTLINE_HALO_WGSL).toContain('computeStructureEntropy(content, stepPx)');
    // 2×2 双线性：恰好 4 次 textureLoad + 两次 mix；旧的直接整数读法不再存在
    expect((OUTLINE_HALO_WGSL.match(/textureLoad\(outlineDepthTex/g) ?? []).length).toBe(4);
    expect(OUTLINE_HALO_WGSL).toContain('return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);');
    expect(OUTLINE_HALO_WGSL).not.toContain('textureLoad(outlineDepthTex, px, 0)');
    // CPU 侧：缺省 0；setCameraJitter 缓存抖动；null 复位
    const pass = new OutlineHaloPass(null);
    const jx = (): number => (pass as unknown as { _jitterX: number })._jitterX;
    const jy = (): number => (pass as unknown as { _jitterY: number })._jitterY;
    expect([jx(), jy()]).toEqual([0, 0]);
    expect(() => pass.setCameraJitter({ x: 1.5, y: -0.5 })).not.toThrow();
    expect([jx(), jy()]).toEqual([1.5, -0.5]);
    pass.setCameraJitter(null);
    expect([jx(), jy()]).toEqual([0, 0]);
  });

  it('TAA 抖动写入 UBO：halo.zw = (jx, jy)；null → (0, 0)（TAA 关 / 非时域帧逐位同引入前）', () => {
    const h = makeHarness();
    const outline = new OutlineHaloPass(h.ctx);
    outline.setSources({} as GPUTextureView, {} as GPUTextureView);
    outline.setCameraJitter({ x: 1.5, y: -0.5 });
    outline.execute(h.encoder, {} as GPUTextureView, 0);
    expect(Array.from(f32(lastWrite(h, 'OutlineHaloPass.Uniforms')).subarray(6, 8)))
      .toEqual([Math.fround(1.5), Math.fround(-0.5)]);
    outline.setCameraJitter(null);
    outline.execute(h.encoder, {} as GPUTextureView, 0);
    expect(Array.from(f32(lastWrite(h, 'OutlineHaloPass.Uniforms')).subarray(6, 8))).toEqual([0, 0]);
    outline.destroy();
  });
});

// ── 3. FireSpreadCA ──────────────────────────────────────────────────────────

describe('FireSpreadCA：Rothermel 简化速率 + 元胞自动机', () => {
  const N = 64;
  const CELL = 30;

  function grid(nx: number, ny: number, fill: (ix: number, iy: number) => number): Float32Array {
    const a = new Float32Array(nx * ny);
    for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) a[iy * nx + ix] = fill(ix, iy);
    return a;
  }
  /** 两个 TypedArray 逐元素逐位相等。 */
  function sameBytes(x: ArrayBufferView, y: ArrayBufferView): boolean {
    const a = new Uint8Array(x.buffer, x.byteOffset, x.byteLength);
    const b = new Uint8Array(y.buffer, y.byteOffset, y.byteLength);
    return a.length === b.length && a.every((v, i) => v === b[i]);
  }
  /** 非未燃格相对种子的最大距离（米）与东 / 西 / 北 / 南四个方向的触角（格）。 */
  function extents(ca: FireSpreadCA, sx: number, sy: number): { maxM: number; e: number; w: number; n: number; s: number } {
    let maxCells = 0;
    let e = 0, w = 0, n = 0, s = 0;
    for (let iy = 0; iy < ca.ny; iy++) {
      for (let ix = 0; ix < ca.nx; ix++) {
        if (ca.state[iy * ca.nx + ix] === FIRE_INTACT) continue;
        const d = Math.hypot(ix - sx, iy - sy);
        if (d > maxCells) maxCells = d;
        if (iy === sy) { if (ix - sx > e) e = ix - sx; if (sx - ix > w) w = sx - ix; }
        if (ix === sx) { if (iy - sy > n) n = iy - sy; if (sy - iy > s) s = sy - iy; }
      }
    }
    return { maxM: maxCells * ca.cellSizeM, e, w, n, s };
  }

  it('rothermelSpreadRate：R0 按燃料、顺风加倍 / 逆风归零、上坡加速 / 下坡减速、湿度 100% 归零', () => {
    const base = { fuel: 3, windSpeedMs: 0, windToDirDeg: 0, spreadDirDeg: 0, slopeTan: 0, moisture: 0 };
    for (const f of [0, 1, 2, 3]) expect(rothermelSpreadRate({ ...base, fuel: f })).toBe(FUEL_BASE_SPREAD_RATE[f]);
    const windy = { ...base, fuel: 2, windSpeedMs: 8, windToDirDeg: 90 };
    expect(rothermelSpreadRate({ ...windy, spreadDirDeg: 90 })).toBeCloseTo(12, 12);     // 顺风 φw = 1
    expect(rothermelSpreadRate({ ...windy, spreadDirDeg: 270 })).toBe(0);                 // 逆风 φw = −1
    expect(rothermelSpreadRate({ ...windy, spreadDirDeg: 0 })).toBe(6);                   // 侧风 φw = 0
    expect(rothermelSpreadRate({ ...windy, spreadDirDeg: 45 })).toBeCloseTo(6 * (1 + Math.cos(Math.PI / 4)), 12);
    const tan30 = Math.tan(30 * Math.PI / 180);
    const up = rothermelSpreadRate({ ...base, slopeTan: tan30 });
    const down = rothermelSpreadRate({ ...base, slopeTan: -tan30 });
    expect(up).toBeGreaterThan(9);
    expect(down).toBeLessThan(9);
    expect(up - 9).toBeCloseTo(9 * 0.075 * tan30, 12);                                    // φs = 0.075 · tan
    expect(rothermelSpreadRate({ ...base, moisture: 1 })).toBe(0);
    expect(rothermelSpreadRate({ ...base, moisture: 0.5 })).toBe(4.5);
    expect(rothermelSpreadRate({ ...base, windSpeedMs: 24, windToDirDeg: 0, spreadDirDeg: 180 })).toBe(0); // 1 + φw < 0 钳 0
    expect(() => rothermelSpreadRate({ ...base, windSpeedMs: Number.NaN })).toThrow(/有限数/);
    expect(() => rothermelSpreadRate({ ...base, fuel: Number.NaN })).toThrow(/fuel/);
  });

  it('无风平地圆形蔓延：燃料 1（R0 = 3）燃烧 t 分钟后半径 ≈ R·t（±10%），各向触角相差 ≤ 1 格', () => {
    const fuel = new Uint8Array(N * N).fill(1);
    const ca = new FireSpreadCA({ nx: N, ny: N, cellSizeM: CELL, fuel, dem: new Float32Array(N * N).fill(100), burnDurationMin: 1e6 });
    expect(ca.ignite(32, 32)).toBe(true);
    const s = ca.run(200, 1);
    expect(s.elapsedMin).toBe(200);
    const R = FUEL_BASE_SPREAD_RATE[1] * 200;               // 600 m
    const ex = extents(ca, 32, 32);
    expect(Math.abs(ex.maxM / R - 1)).toBeLessThan(0.1);    // 570.8 m（−4.9%，差一步的离散化）
    expect(Math.abs(ex.e - 19)).toBeLessThanOrEqual(1);
    expect(Math.abs(ex.n - 19)).toBeLessThanOrEqual(1);
    expect(Math.abs(ex.e - ex.n)).toBeLessThanOrEqual(1);   // 各向同性
    expect(Math.abs(ex.e - ex.w)).toBeLessThanOrEqual(1);
    // 面积等效半径（八邻域 chamfer 八边形 ≈ 0.90·π r²）也在 ±10% 内
    const rEq = Math.sqrt(s.burnedAreaM2 / Math.PI);
    expect(Math.abs(rEq / R - 1)).toBeLessThan(0.1);
    expect(s.averageSpreadRateMPerMin).toBeGreaterThan(2.7);
    expect(s.averageSpreadRateMPerMin).toBeLessThan(3.0);
    // 燃料 0 不燃
    const fuel0 = new Uint8Array(N * N);
    const ca0 = new FireSpreadCA({ nx: N, ny: N, cellSizeM: CELL, fuel: fuel0 });
    expect(ca0.ignite(32, 32)).toBe(false);
    ca0.run(20);
    expect(ca0.getStats().burnedCells + ca0.getStats().burningCells).toBe(0);
  });

  it('上坡加速：东高西低的坡面，火往东（上坡）跑得比往西（下坡）远；平地两侧对称', () => {
    const fuel = new Uint8Array(N * N).fill(1);
    const tan20 = Math.tan(20 * Math.PI / 180);
    const slopeDem = grid(N, N, (ix) => ix * CELL * tan20);
    const up = new FireSpreadCA({ nx: N, ny: N, cellSizeM: CELL, fuel, dem: slopeDem, burnDurationMin: 1e6, slopeCoefficient: 1.0 });
    up.ignite(32, 32);
    up.run(120);
    const eu = extents(up, 32, 32);
    expect(eu.e).toBeGreaterThan(eu.w + 4);
    const flat = new FireSpreadCA({ nx: N, ny: N, cellSizeM: CELL, fuel, dem: grid(N, N, () => 500), burnDurationMin: 1e6, slopeCoefficient: 1.0 });
    flat.ignite(32, 32);
    flat.run(120);
    const ef = extents(flat, 32, 32);
    expect(Math.abs(ef.e - ef.w)).toBeLessThanOrEqual(1);
    expect(eu.e).toBeGreaterThan(ef.e);
    expect(eu.w).toBeLessThan(ef.w);
  });

  it('逆风减速：风往东吹（windDirDeg 90, 8 m/s）→ 东侧触角远大于西侧；侧风对称', () => {
    const fuel = new Uint8Array(N * N).fill(1);
    const ca = new FireSpreadCA({ nx: N, ny: N, cellSizeM: CELL, fuel, burnDurationMin: 1e6, windDirDeg: 90, windSpeedMs: 8 });
    ca.ignite(32, 32);
    ca.run(120);
    const ex = extents(ca, 32, 32);
    expect(ex.e).toBeGreaterThan(20);                      // 顺风 6 m/min × 120 min / 30 m = 24 格
    expect(ex.w).toBeLessThanOrEqual(3);                   // 逆风 R = 0，只靠对角绕行
    expect(Math.abs(ex.n - ex.s)).toBeLessThanOrEqual(1);
    // 换风向后对调
    ca.setWeather({ windDirDeg: 270 });
    ca.reset();
    ca.ignite(32, 32);
    ca.run(120);
    const ex2 = extents(ca, 32, 32);
    expect(ex2.w).toBeGreaterThan(20);
    expect(ex2.e).toBeLessThanOrEqual(3);
    expect(() => ca.setWeather({ windSpeedMs: Number.NaN })).toThrow(/有限数/);
    expect(ca.windDirDeg).toBe(270);
  });

  it('湿度 100% 不蔓延：只有种子燃尽，run 提前停止；湿度 50% 蔓延约一半', () => {
    const fuel = new Uint8Array(N * N).fill(1);
    const wet = new FireSpreadCA({ nx: N, ny: N, cellSizeM: CELL, fuel, moisture: 1, burnDurationMin: 20 });
    wet.ignite(32, 32);
    const s = wet.run(200);
    expect(s.stepCount).toBeLessThan(30);                  // 火熄灭后不再推进
    expect(s.burnedCells).toBe(1);
    expect(s.burningCells).toBe(0);
    expect(s.intactCells).toBe(N * N - 1);
    const half = new FireSpreadCA({ nx: N, ny: N, cellSizeM: CELL, fuel, moisture: 0.5, burnDurationMin: 1e6 });
    half.ignite(32, 32);
    half.run(200);
    const eh = extents(half, 32, 32);
    expect(Math.abs(eh.maxM / 300 - 1)).toBeLessThan(0.15);   // R = 1.5 m/min → 300 m
  });

  it('确定性：同输入（含 jitter 0.3）两次运行状态逐位一致；不同种子结果不同；reset 回到初态', () => {
    const fuel = new Uint8Array(N * N).fill(2);
    const make = (seed: number): FireSpreadCA => {
      const ca = new FireSpreadCA({
        nx: N, ny: N, cellSizeM: CELL, fuel, burnDurationMin: 40, windDirDeg: 45, windSpeedMs: 5,
        moisture: 0.1, jitter: 0.3, seed,
      });
      ca.ignite(31, 33);
      ca.run(80);
      return ca;
    };
    const a = make(7);
    const b = make(7);
    const c = make(8);
    expect(sameBytes(a.state, b.state)).toBe(true);
    expect(sameBytes(a.heat, b.heat)).toBe(true);
    expect(Array.from(a.state)).not.toEqual(Array.from(c.state));
    expect(a.getStats()).toEqual(b.getStats());
    a.reset();
    expect(Array.from(a.state).every((v) => v === FIRE_INTACT)).toBe(true);
    expect(a.elapsedMin).toBe(0);
    expect(a.seeds).toEqual([]);
    a.ignite(31, 33);
    a.run(80);
    expect(Array.from(a.state)).toEqual(Array.from(b.state));   // reset 后重跑逐位一致
  });

  it('getStats 面积守恒：burning + burned + intact = nx·ny（掩膜求和同）、面积 = 格数 × 格面积、燃尽时长按燃料倍率', () => {
    const fuel = new Uint8Array(N * N);
    for (let i = 0; i < N * N; i++) fuel[i] = (i % 3) + 1;
    const ca = new FireSpreadCA({ nx: N, ny: N, cellSizeM: CELL, fuel, burnDurationMin: 10, windDirDeg: 0, windSpeedMs: 3, moisture: 0.1 });
    ca.ignite(32, 32);
    for (let i = 0; i < 60; i++) {
      const s = ca.step(1);
      expect(s.burningCells + s.burnedCells + s.intactCells).toBe(N * N);
      expect(s.burningAreaM2).toBe(s.burningCells * CELL * CELL);
      expect(s.burnedAreaM2).toBe((s.burningCells + s.burnedCells) * CELL * CELL);
      expect(s.elapsedMin).toBe(i + 1);
    }
    const g = ca.getState();
    let sum = 0;
    for (let i = 0; i < N * N; i++) sum += g.burning[i] + g.burned[i] + g.intact[i];
    expect(sum).toBe(N * N);
    expect(g.burning.every((v) => v === 0 || v === 1)).toBe(true);
    // 种子（燃料 (32·64+32) % 3 + 1 = 2）燃烧 10 × 1 = 10 分钟后 burned
    const seedFuel = fuel[32 * N + 32];
    expect(ca.state[32 * N + 32]).toBe(FIRE_BURNED);
    const ca2 = new FireSpreadCA({ nx: N, ny: N, cellSizeM: CELL, fuel, burnDurationMin: 10 });
    ca2.ignite(32, 32);
    ca2.step(10 * (FUEL_BURN_DURATION_FACTOR[seedFuel]) - 0.5);
    expect(ca2.state[32 * N + 32]).toBe(FIRE_BURNING);
    ca2.step(0.5);
    expect(ca2.state[32 * N + 32]).toBe(FIRE_BURNED);
    expect(DEFAULT_BURN_DURATION_MIN).toBeGreaterThan(0);
  });

  it('构造 / ignite / step / run 入参校验', () => {
    const fuel = new Uint8Array(16).fill(1);
    expect(() => new FireSpreadCA({ nx: 1, ny: 4, cellSizeM: 10, fuel })).toThrow(/≥ 2/);
    expect(() => new FireSpreadCA({ nx: 4, ny: 4, cellSizeM: 0, fuel })).toThrow(/cellSizeM/);
    expect(() => new FireSpreadCA({ nx: 4, ny: 4, cellSizeM: 10, fuel: new Uint8Array(8) })).toThrow(/长度 16/);
    expect(() => new FireSpreadCA({ nx: 4, ny: 4, cellSizeM: 10, fuel: new Uint8Array(16).fill(4) })).toThrow(/超出 0–3/);
    expect(() => new FireSpreadCA({ nx: 4, ny: 4, cellSizeM: 10, fuel, dem: new Float32Array([Number.NaN, 0, 0, 0]) })).toThrow(/dem/);
    expect(() => new FireSpreadCA({ nx: 4, ny: 4, cellSizeM: 10, fuel, burnDurationMin: 0 })).toThrow(/burnDurationMin/);
    expect(() => new FireSpreadCA({ nx: 4, ny: 4, cellSizeM: 10, fuel, jitter: 2 })).toThrow(/jitter/);
    expect(() => new FireSpreadCA({ nx: 4, ny: 4, cellSizeM: 10, fuel, seed: -1 })).toThrow(/seed/);
    expect(() => new FireSpreadCA({ nx: 4, ny: 4, cellSizeM: 10, fuel, moisture: Number.NaN })).toThrow(/有限数/);
    expect(() => new FireSpreadCA(null as unknown as FireSpreadCAOptions)).toThrow(/对象/);
    const ca = new FireSpreadCA({ nx: 4, ny: 4, cellSizeM: 10, fuel });
    expect(() => ca.ignite(4, 0)).toThrow(/越界/);
    expect(() => ca.ignite(1.5, 0)).toThrow(/越界/);
    expect(() => ca.step(0)).toThrow(/dtMin/);
    expect(() => ca.run(-1)).toThrow(/nSteps/);
    expect(ca.run(0)).toEqual(ca.getStats());
    expect(ca.getStats().maxSpreadDistanceM).toBe(0);
  });
});

describe('createFireMesh：贴地面四边形网格', () => {
  const BOUNDS = { west: 114.28, south: 30.52, east: 114.34, north: 30.58 };
  const heightAt = (lon: number, lat: number): number => 200 + 1000 * (lat - 30.52) + 300 * (lon - 114.28);

  it('每格 4 顶点 2 三角；顶点 = ecefFromLonLatHeight(lon, lat, heightAt + lift) 相对 RTC 中心；法线径向朝上；uv.x = 调色板槽', () => {
    const nx = 12;
    const ny = 10;
    const fuel = new Uint8Array(nx * ny);
    for (let i = 0; i < nx * ny; i++) fuel[i] = i % 4;
    const ca = new FireSpreadCA({ nx, ny, cellSizeM: 50, fuel, burnDurationMin: 1e6 });
    ca.ignite(5, 5);
    ca.run(30);
    const mesh = createFireMesh(ca, BOUNDS, heightAt, { liftM: 3 });
    expect(mesh.cellCount).toBe(nx * ny);
    expect(mesh.vertexCount).toBe(nx * ny * 4);
    expect(mesh.triangleCount).toBe(nx * ny * 2);
    expect(mesh.vertices.length).toBe(nx * ny * 4 * 8);
    expect(mesh.indices.length).toBe(nx * ny * 6);
    expect(mesh.palette.length).toBe(FIRE_PALETTE_SIZE * 4);
    const dLon = (BOUNDS.east - BOUNDS.west) / nx;
    const dLat = (BOUNDS.north - BOUNDS.south) / ny;
    const p: [number, number, number] = [0, 0, 0];
    const originRef: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight((BOUNDS.west + BOUNDS.east) / 2, (BOUNDS.south + BOUNDS.north) / 2, 0, originRef);
    expect(Array.from(mesh.origin)).toEqual(originRef);
    // 逐顶点核对（f32 量化后比对）
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const cell = iy * nx + ix;
        const corners: Array<[number, number]> = [
          [BOUNDS.west + ix * dLon, BOUNDS.south + iy * dLat],
          [BOUNDS.west + (ix + 1) * dLon, BOUNDS.south + iy * dLat],
          [BOUNDS.west + (ix + 1) * dLon, BOUNDS.south + (iy + 1) * dLat],
          [BOUNDS.west + ix * dLon, BOUNDS.south + (iy + 1) * dLat],
        ];
        for (let v = 0; v < 4; v++) {
          const vi = cell * 4 + v;
          const [lon, lat] = corners[v];
          ecefFromLonLatHeight(lon, lat, heightAt(lon, lat) + 3, p);
          for (let k = 0; k < 3; k++) {
            expect(mesh.positions[vi * 3 + k]).toBe(Math.fround(p[k]));
            expect(mesh.vertices[vi * 8 + k]).toBe(Math.fround(p[k] - originRef[k]));
            expect(mesh.vertices[vi * 8 + 3 + k]).toBeCloseTo(p[k] / Math.hypot(p[0], p[1], p[2]), 6);
          }
          const slot = firePaletteSlot(ca.state[cell], fuel[cell]);
          expect(mesh.vertices[vi * 8 + 6]).toBe(Math.fround((slot + 0.5) / FIRE_PALETTE_SIZE));
          expect(mesh.vertices[vi * 8 + 7]).toBe(0.5);
          expect(Array.from(mesh.colors.subarray(vi * 4, vi * 4 + 4))).toEqual(Array.from(FIRE_PALETTE[slot]).map((c) => Math.fround(c)));
        }
        const ii = cell * 6;
        expect(Array.from(mesh.indices.subarray(ii, ii + 6))).toEqual([cell * 4, cell * 4 + 1, cell * 4 + 2, cell * 4, cell * 4 + 2, cell * 4 + 3]);
      }
    }
    // 调色板 rgba8
    expect(Array.from(mesh.palette.subarray(0, 4))).toEqual([199, 184, 148, 255]);
    expect(Array.from(mesh.palette.subarray(20, 24))).toEqual([56, 51, 48, 255]);
    // 槽位：燃烧 4 / 过火 5 / intact 按燃料
    expect(firePaletteSlot(FIRE_BURNING, 1)).toBe(4);
    expect(firePaletteSlot(FIRE_BURNED, 3)).toBe(5);
    expect(firePaletteSlot(FIRE_INTACT, 2)).toBe(2);
    expect(firePaletteSlot(FIRE_INTACT, 9)).toBe(3);
  });

  it('非法 bounds / heightAt / 网格尺寸抛错；缺省 lift = 2', () => {
    const ca = new FireSpreadCA({ nx: 2, ny: 2, cellSizeM: 10, fuel: new Uint8Array(4).fill(1) });
    expect(() => createFireMesh(ca, { west: 1, south: 0, east: 1, north: 1 }, heightAt)).toThrow(/west < east/);
    expect(() => createFireMesh(ca, { west: 0, south: 0, east: 181, north: 1 }, heightAt)).toThrow(/经纬度范围/);
    expect(() => createFireMesh(ca, { west: 0, south: 0, east: 1, north: Number.NaN }, heightAt)).toThrow(/有限数/);
    expect(() => createFireMesh(ca, BOUNDS, () => Number.NaN)).toThrow(/非有限数/);
    expect(() => createFireMesh(ca, BOUNDS, null as unknown as () => number)).toThrow(/函数/);
    expect(() => createFireMesh({ nx: 2, ny: 2, state: [0], fuel: [0] }, BOUNDS, heightAt)).toThrow(/至少 4 个/);
    const mesh = createFireMesh(ca, BOUNDS, () => 0);
    const p: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight(BOUNDS.west, BOUNDS.south, 2, p);
    expect(mesh.positions[0]).toBe(Math.fround(p[0]));
  });
});
