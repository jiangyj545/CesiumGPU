import { beforeAll, describe, expect, it, vi } from 'vitest';
import {
  LBM_D2Q9_STEP_WGSL,
  CFD_SLICE_RENDER_WGSL,
  CFD_GEO_SLICE_WGSL,
  cfdMacroStride,
  cfdMacroBytesPerRow,
} from '../src/shaders/LbmComputeShader';
import { LbmCpuSolver, CfdWindField } from '../src/effect/CfdWindField';
import { CfdGeoSlice } from '../src/effect/CfdGeoSlice';
import { ecefFromLonLatHeight } from '../src/terrain/TerrainProvider';
import { Camera } from '../src/scene/Camera';
import type { Context } from '../src/renderer/Context';
import {
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  ruleSensitivity,
  structDef,
} from './shaders/wgslUniformLayout';

/**
 * 任务 B — CFD 风场贴地切片 + 障碍物批量接口（纯 CPU / 字符串 / 记录型桩 device，
 * 桩范式沿用 tests/localLightingPass.spec.ts）：
 *   1. 宏观场行距 `cfdMacroStride` = align256(nx·16)/16（nx=64/65/17 钉值）；compute
 *      与两个渲染 WGSL 都按同一行距索引；CPU `packMacroscopic` 与 `computeMacroscopic`
 *      同值同行距；
 *   2. `LbmCpuSolver.setObstacles` / `CfdWindField.setObstacles`：solidMask = 矩形并集
 *      （旧的清掉）、reset 后总质量回到初值（< 0.5%）、GPU 侧重传 Solid/F0/F1；
 *   3. `CfdGeoSlice`：顶点数 = nx×ny、位置全有限且精确贴地
 *      （(|p|/|p0| − 1)·EARTH_SCALE ≈ heightM ± 0.01 m）、四角经纬度映射、索引数、
 *      rgba32float 纹理 / BGL / 96 B UBO / execute 时 viewProj+params 上传与
 *      copyBufferToTexture（bytesPerRow = 行距×16）、setTargetFormat 只重建管线、
 *      setBounds / setHeightM 重建顶点且旧 buffer 销毁、非法入参抛错不改状态；
 *   4. `CfdWindField.fullscreenSlice=false` 只发 compute 不发 render pass；true 时
 *      compute + 1 个全屏 pass（旧路径）；compute UBO p1.z = 行距、render UBO 32 B；
 *   5. WGSL 文本：贴地切片 `textureSampleLevel` + `@binding(1) var macroTex :
 *      texture_2d<f32>`；全屏切片 uv→NDC 竖直翻转保留；三个 uniform struct 两种
 *      vec2 对齐规则下布局一致（Chrome 157 对齐漂移守卫）。
 */

const ES = Camera.EARTH_SCALE;

// ── GPU 常量（node 环境注入，取 WebGPU 规范真值，位运算可对账）─────────────
const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;
const STAGE_COMPUTE = 4;
const BUF_STORAGE = 0x80;
const BUF_COPY_SRC = 0x04;
const BUF_COPY_DST = 0x08;
const BUF_INDEX = 0x10;
const BUF_VERTEX = 0x20;
const BUF_UNIFORM = 0x40;
const TEX_COPY_DST = 0x02;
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
  f32: Float32Array;
}
interface CopyRec {
  buffer: BufRec | undefined;
  texture: TexRec | undefined;
  bytesPerRow: number | undefined;
  rowsPerImage: number | undefined;
  size: readonly number[];
}

interface MockHarness {
  ctx: Context;
  device: unknown;
  buffers: BufRec[];
  textures: TexRec[];
  writes: WriteRec[];
  copies: CopyRec[];
  samplers: GPUSamplerDescriptor[];
  modules: string[];
  bgls: { label: string | undefined; entries: GPUBindGroupLayoutEntry[] }[];
  bindGroups: { label: string | undefined; entries: GPUBindGroupEntry[] }[];
  pipelineLayouts: { label: string | undefined; groups: unknown[] }[];
  renderPipelines: GPURenderPipelineDescriptor[];
  computePipelines: number;
  encoder: GPUCommandEncoder;
  computePasses: number;
  renderPasses: number;
  draws: number[];
}

/** 记录型桩 device：buffer / texture / sampler / module / BGL / bind group / 管线 /
 *  compute & render pass / copyBufferToTexture 全部留痕。`float32Filterable` 模拟
 *  设备是否有 float32-filterable 特性（决定 rgba32float 能否线性过滤）。 */
function makeHarness(float32Filterable = false): MockHarness {
  const h: MockHarness = {
    ctx: null as unknown as Context,
    device: null,
    buffers: [],
    textures: [],
    writes: [],
    copies: [],
    samplers: [],
    modules: [],
    bgls: [],
    bindGroups: [],
    pipelineLayouts: [],
    renderPipelines: [],
    computePipelines: 0,
    encoder: null as unknown as GPUCommandEncoder,
    computePasses: 0,
    renderPasses: 0,
    draws: [],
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
          const view = { label: v?.label ?? `${desc.label}.View` };
          rec.views.push(view);
          return view as unknown as GPUTextureView;
        },
        destroy: rec.destroy,
      } as unknown as GPUTexture;
    },
    createSampler: (desc: GPUSamplerDescriptor): GPUSampler => {
      h.samplers.push(desc);
      return { label: desc.label } as unknown as GPUSampler;
    },
    createShaderModule: (desc: GPUShaderModuleDescriptor): GPUShaderModule => {
      h.modules.push(desc.code as string);
      return { label: desc.label } as unknown as GPUShaderModule;
    },
    createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor): GPUBindGroupLayout => {
      const rec = { label: desc.label, entries: desc.entries };
      h.bgls.push(rec);
      return rec as unknown as GPUBindGroupLayout;
    },
    createPipelineLayout: (desc: GPUPipelineLayoutDescriptor): GPUPipelineLayout => {
      const rec = { label: desc.label, groups: desc.bindGroupLayouts as unknown[] };
      h.pipelineLayouts.push(rec);
      return {
        label: desc.label,
        getBindGroupLayout: (i: number) => rec.groups[i],
      } as unknown as GPUPipelineLayout;
    },
    createComputePipeline: (desc: GPUComputePipelineDescriptor): GPUComputePipeline => {
      h.computePipelines += 1;
      return { label: desc.label } as unknown as GPUComputePipeline;
    },
    createRenderPipeline: (desc: GPURenderPipelineDescriptor): GPURenderPipeline => {
      h.renderPipelines.push(desc);
      return { label: desc.label } as unknown as GPURenderPipeline;
    },
    createBindGroup: (desc: GPUBindGroupDescriptor): GPUBindGroup => {
      const rec = { label: desc.label, entries: desc.entries };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer: vi.fn((buffer: BufRec, _offset: number, data: BufferSource) => {
        h.writes.push({ label: buffer.label, f32: new Float32Array(data as Float32Array) });
      }),
    },
    features: { has: (name: string) => name === 'float32-filterable' && float32Filterable },
  };
  h.device = device;

  const pass = () => ({
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(),
    dispatchWorkgroups: vi.fn(),
    draw: vi.fn((n: number) => { h.draws.push(n); }),
    drawIndexed: vi.fn((n: number) => { h.draws.push(n); }),
    end: vi.fn(),
  });
  h.encoder = {
    // 真实签名 copyBufferToTexture(source: GPUTexelCopyBufferInfo, destination:
    // GPUTexelCopyTextureInfo, copySize)——bytesPerRow / rowsPerImage 直接挂在 source 上
    // （不在 source.layout 下；用真类型声明防再漂移）。
    copyBufferToTexture: vi.fn(
      (source: GPUTexelCopyBufferInfo, destination: GPUTexelCopyTextureInfo, size: GPUExtent3D) => {
        h.copies.push({
          buffer: source.buffer as unknown as BufRec,
          texture: destination.texture as unknown as TexRec,
          bytesPerRow: source.bytesPerRow,
          rowsPerImage: source.rowsPerImage,
          size: size as readonly number[],
        });
      },
    ),
    beginComputePass: vi.fn(() => { h.computePasses += 1; return pass(); }),
    beginRenderPass: vi.fn(() => { h.renderPasses += 1; return pass(); }),
  } as unknown as GPUCommandEncoder;

  h.ctx = {
    initialized: true,
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 640,
    drawingBufferHeight: 360,
    writeBuffer: vi.fn(),
  } as unknown as Context;
  return h;
}

/** 取**最后一个**同标签 buffer（setBounds / setHeightM 会重建顶点 buffer，旧的销毁后仍在记录里）。 */
function buf(h: MockHarness, label: string): BufRec | undefined {
  const list = h.buffers.filter((b) => b.label === label);
  return list[list.length - 1];
}
function buffers(h: MockHarness, label: string): BufRec[] {
  return h.buffers.filter((b) => b.label === label);
}
function writes(h: MockHarness, label: string): WriteRec[] {
  return h.writes.filter((w) => w.label === label);
}
function lastWrite(h: MockHarness, label: string): WriteRec {
  const list = writes(h, label);
  return list[list.length - 1];
}
function sum(arr: Float32Array): number {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return s;
}
/** 顶点 i 的径向高度（米）：(|p| / |p0| − 1)·a，p0 = 同经纬度 h=0 的椭球面点。 */
function vertexHeightM(slice: CfdGeoSlice, i: number): number {
  const p = slice.positions;
  const ix = i % slice.nx;
  const iy = Math.floor(i / slice.nx);
  const [lon, lat] = slice.cellToLonLat(ix, iy);
  const p0: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(lon, lat, 0, p0);
  const r = Math.hypot(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
  const r0 = Math.hypot(p0[0], p0[1], p0[2]);
  return (r / r0 - 1) * ES;
}
function fakeCamera(): Camera {
  const values = new Float32Array(16);
  for (let i = 0; i < 16; i++) values[i] = i + 0.5;
  return { viewProjectionMatrix: { values } } as unknown as Camera;
}

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { COPY_SRC: 0x01, COPY_DST: TEX_COPY_DST, TEXTURE_BINDING: TEX_TEXTURE_BINDING, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: STAGE_VERTEX, FRAGMENT: STAGE_FRAGMENT, COMPUTE: STAGE_COMPUTE };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: BUF_COPY_SRC, COPY_DST: BUF_COPY_DST, INDEX: BUF_INDEX, VERTEX: BUF_VERTEX, UNIFORM: BUF_UNIFORM, STORAGE: BUF_STORAGE };
});

// ── 1. 行距 ─────────────────────────────────────────────────────────────────

describe('cfdMacroStride：_bufMacro 行距 = align256(nx·16)/16', () => {
  it('nx=64 / 65 / 17 钉值；bytesPerRow 恒为 256 的倍数且 ≥ nx·16', () => {
    expect(cfdMacroStride(64)).toBe(64);   // 1024 B 正好对齐 → 无填充
    expect(cfdMacroStride(65)).toBe(80);   // 1040 B → 1280 B（15 个 vec4 填充）
    expect(cfdMacroStride(17)).toBe(32);   // 272 B → 512 B
    expect(cfdMacroStride(16)).toBe(16);
    expect(cfdMacroStride(1)).toBe(16);
    for (const nx of [1, 8, 16, 17, 31, 64, 65, 100, 256]) {
      const bpr = cfdMacroBytesPerRow(nx);
      expect(bpr % 256).toBe(0);
      expect(bpr).toBeGreaterThanOrEqual(nx * 16);
      expect(bpr).toBe(cfdMacroStride(nx) * 16);
    }
  });

  it('compute 与全屏切片 WGSL 都按行距索引（p1.z / rowStride.x）', () => {
    expect(LBM_D2Q9_STEP_WGSL).toContain('let macroIdx = gid.y * rowStride + gid.x;');
    expect(LBM_D2Q9_STEP_WGSL).toContain('macroOut[macroIdx] = vec4<f32>(safeRho, ux, uy, 0.0);');
    expect(LBM_D2Q9_STEP_WGSL).toContain('macroOut[macroIdx] = vec4<f32>(1.0, 0.0, 0.0, 1.0);');
    expect(LBM_D2Q9_STEP_WGSL).toContain('let rowStride = max(u32(params.p1.z), nx);');
    // 旧的紧密索引不得残留
    expect(LBM_D2Q9_STEP_WGSL).not.toContain('macroOut[idx]');
    expect(CFD_SLICE_RENDER_WGSL).toContain('let rowStride = max(u32(max(cfg.rowStride.x, 0.0)), nx);');
    expect(CFD_SLICE_RENDER_WGSL).toContain('macroField[iy * rowStride + ix]');
    expect(CFD_SLICE_RENDER_WGSL).not.toContain('macroField[iy * nx + ix]');
  });

  it('CPU packMacroscopic 与 computeMacroscopic 同值、按行距排布、行尾填 0', () => {
    const solver = new LbmCpuSolver({ nx: 17, ny: 9, tau: 0.6, inletUx: 0.1 });
    solver.addBoxObstacle(3, 2, 6, 5);
    solver.step(20);
    const stride = cfdMacroStride(17); // 32
    const packed = solver.packMacroscopic();
    expect(packed.length).toBe(stride * 9 * 4);
    const field = solver.computeMacroscopic();
    for (let y = 0; y < 9; y++) {
      for (let x = 0; x < stride; x++) {
        const o = (y * stride + x) * 4;
        if (x >= 17) {
          for (let k = 0; k < 4; k++) expect(packed[o + k]).toBe(0); // 行尾填充
          continue;
        }
        const i = y * 17 + x;
        if (solver.solidMask[i]) {
          expect([packed[o], packed[o + 1], packed[o + 2], packed[o + 3]]).toEqual([1, 0, 0, 1]);
        } else {
          expect(packed[o]).toBeCloseTo(field.density[i], 5);
          expect(packed[o + 1]).toBeCloseTo(field.ux[i], 5);
          expect(packed[o + 2]).toBeCloseTo(field.uy[i], 5);
          expect(packed[o + 3]).toBe(0);
        }
      }
    }
  });
});

// ── 2. setObstacles ─────────────────────────────────────────────────────────

describe('setObstacles：批量替换 solidMask + 重传 GPU + 质量守恒', () => {
  it('LbmCpuSolver.setObstacles = 矩形并集、旧的清掉、越界钳到网格、空数组清空', () => {
    const solver = new LbmCpuSolver({ nx: 32, ny: 20, tau: 0.6, inletUx: 0.1 });
    solver.addBoxObstacle(2, 2, 5, 5);
    solver.step(40);
    solver.setObstacles([
      { x0: 10, y0: 8, x1: 14, y1: 12 },
      { x0: 12, y0: 10, x1: 20, y1: 11 }, // 与前者重叠 → 并集
      { x0: 30, y0: 18, x1: 40, y1: 30 }, // 越界 → 钳到 [30,31]×[18,19]
    ]);
    let count = 0;
    for (let y = 0; y < 20; y++) {
      for (let x = 0; x < 32; x++) {
        const inA = x >= 10 && x <= 14 && y >= 8 && y <= 12;
        const inB = x >= 12 && x <= 20 && y >= 10 && y <= 11;
        const inC = x >= 30 && x <= 31 && y >= 18 && y <= 19;
        const expected = inA || inB || inC ? 1 : 0;
        expect(solver.solidMask[y * 32 + x]).toBe(expected);
        count += expected;
      }
    }
    expect(count).toBe(25 + 18 - 6 + 4); // A 25 ∪ B 18（重叠 6）∪ C 4
    // 旧的 (2..5, 2..5) 已清
    expect(solver.solidMask[2 * 32 + 2]).toBe(0);

    solver.setObstacles([]);
    expect(solver.solidMask.some((v) => v !== 0)).toBe(false);
  });

  it('CfdWindField.setObstacles：reset 后总质量回到初值（< 0.5%）、stepCount 归零、重传 Solid/F0/F1', () => {
    const h = makeHarness();
    const wind = new CfdWindField(h.ctx, { nx: 24, ny: 16, tau: 0.6, inletUx: 0.1 });
    wind.prepare();
    const massInit = 24 * 16; // 构造时每格 ρ=1
    wind.cpuSolver.step(120); // 非周期入口/出口让质量漂移
    const solidBefore = writes(h, 'CfdWindField.Solid').length;
    const f0Before = writes(h, 'CfdWindField.F0').length;
    const f1Before = writes(h, 'CfdWindField.F1').length;

    wind.setObstacles([{ x0: 8, y0: 4, x1: 11, y1: 11 }, { x0: 16, y0: 0, x1: 18, y1: 7 }]);
    const mass = sum(wind.cpuSolver.getDistributionBuffer());
    expect(Math.abs(mass - massInit) / massInit).toBeLessThan(0.005);
    expect(wind.cpuSolver.stepCount).toBe(0);
    // CPU 侧 mask 同步（闭区间：A = x 8..11 × y 4..11、B = x 16..18 × y 0..7）
    expect(wind.cpuSolver.solidMask[4 * 24 + 8]).toBe(1);   // A 左下角
    expect(wind.cpuSolver.solidMask[8 * 24 + 8]).toBe(1);   // A 内部 (8, 8)
    expect(wind.cpuSolver.solidMask[11 * 24 + 11]).toBe(1); // A 右上角
    expect(wind.cpuSolver.solidMask[7 * 24 + 17]).toBe(1);  // B 内部
    expect(wind.cpuSolver.solidMask[8 * 24 + 12]).toBe(0);  // x=12 在 A、B 之外
    expect(wind.cpuSolver.solidMask[12 * 24 + 8]).toBe(0);  // y=12 在 A 之外
    // GPU 侧三份都各重传一次
    expect(writes(h, 'CfdWindField.Solid').length).toBe(solidBefore + 1);
    expect(writes(h, 'CfdWindField.F0').length).toBe(f0Before + 1);
    expect(writes(h, 'CfdWindField.F1').length).toBe(f1Before + 1);
    const solidWrite = lastWrite(h, 'CfdWindField.Solid').f32;
    expect(solidWrite[4 * 24 + 8]).toBe(1);
    expect(solidWrite[8 * 24 + 12]).toBe(0);
    // 再次调用：旧障碍物被替换（并集里没有第一批）
    wind.setObstacles([{ x0: 0, y0: 0, x1: 2, y1: 2 }]);
    expect(wind.cpuSolver.solidMask[4 * 24 + 8]).toBe(0);
    expect(wind.cpuSolver.solidMask[0]).toBe(1);
    wind.destroy();
  });

  it('无 GPU 的 CfdWindField.setObstacles 不抛（下次 prepare 读新状态）', () => {
    const wind = new CfdWindField(null, { nx: 16, ny: 16 });
    expect(() => wind.setObstacles([{ x0: 1, y0: 1, x1: 3, y1: 3 }])).not.toThrow();
    expect(wind.cpuSolver.solidMask[16 + 1]).toBe(1);
    expect(() => wind.prepare()).not.toThrow();
    expect(() => wind.destroy()).not.toThrow();
  });
});

// ── 3. CfdWindField GPU 侧（行距 buffer / fullscreenSlice）────────────────

describe('CfdWindField：_bufMacro 行距布局 + fullscreenSlice 开关', () => {
  it('_bufMacro 大小 = stride×ny×16、含 COPY_SRC；compute UBO p1.z = stride；render UBO 32 B', () => {
    const h = makeHarness();
    const wind = new CfdWindField(h.ctx, { nx: 65, ny: 20, substepsPerFrame: 2, speedScale: 7, opacity: 0.4 });
    wind.prepare();
    const macro = buf(h, 'CfdWindField.Macro')!;
    expect(macro.size).toBe(80 * 20 * 16);
    expect(macro.usage! & BUF_STORAGE).toBeTruthy();
    expect(macro.usage! & BUF_COPY_DST).toBeTruthy();
    expect(macro.usage! & BUF_COPY_SRC).toBeTruthy();
    expect(buf(h, 'CfdWindField.RenderUBO')!.size).toBe(32);
    expect(buf(h, 'CfdWindField.ComputeUBO')!.size).toBe(32);
    // 首帧 CPU 打包上传（行距布局）
    expect(writes(h, 'CfdWindField.Macro').length).toBe(1);
    expect(writes(h, 'CfdWindField.Macro')[0].f32.length).toBe(80 * 20 * 4);
    expect(wind.macroStride).toBe(80);
    expect(wind.macroBytesPerRow).toBe(1280);
    expect(wind.macroBuffer).toBe(macro as unknown as GPUBuffer);

    const target = {} as GPUTextureView;
    wind.fullscreenSlice = false;
    wind.execute(h.encoder, target, 0);
    expect(h.computePasses).toBe(2); // substepsPerFrame
    expect(h.renderPasses).toBe(0);  // 贴地模式不画全屏
    const cs = lastWrite(h, 'CfdWindField.ComputeUBO').f32;
    expect(cs.slice(0, 7)).toEqual(new Float32Array([65, 20, 1 / 0.65, 0.08, 0, 0, 80]));
    // 全屏路径未触发 → 不写 render UBO
    expect(writes(h, 'CfdWindField.RenderUBO').length).toBe(0);

    wind.fullscreenSlice = true;
    wind.execute(h.encoder, target, 0);
    expect(h.computePasses).toBe(4);
    expect(h.renderPasses).toBe(1);
    expect(h.draws).toEqual([3]);
    const rs = lastWrite(h, 'CfdWindField.RenderUBO').f32;
    expect(Array.from(rs)).toEqual([65, 20, 7, Math.fround(0.4), 80, 0, 0, 0]);

    wind.show = false;
    wind.execute(h.encoder, target, 0);
    expect(h.computePasses).toBe(4); // show=false 整体跳过（compute 也停 → 才需要 fullscreenSlice）
    wind.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it('copyMacroToTexture：bytesPerRow = 行距×16、rowsPerImage = ny、尺寸 [nx, ny, 1]；无 GPU 返回 false', () => {
    const h = makeHarness();
    const wind = new CfdWindField(h.ctx, { nx: 65, ny: 20 });
    wind.prepare();
    const tex = h.ctx.device.createTexture({
      label: 'T', size: [65, 20, 1], format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    expect(wind.copyMacroToTexture(h.encoder, tex)).toBe(true);
    expect(h.copies.length).toBe(1);
    expect(h.copies[0].bytesPerRow).toBe(1280);
    expect(h.copies[0].rowsPerImage).toBe(20);
    expect(Array.from(h.copies[0].size)).toEqual([65, 20, 1]);
    expect(h.copies[0].buffer!.label).toBe('CfdWindField.Macro');
    wind.destroy();

    const noGpu = new CfdWindField(null, { nx: 65, ny: 20 });
    expect(noGpu.copyMacroToTexture(h.encoder, tex)).toBe(false);
    expect(h.copies.length).toBe(1);
  });

  it('createGeoSlice 工厂：source / nx / ny / speedScale / opacity 继承', () => {
    const wind = new CfdWindField(null, { nx: 48, ny: 27, speedScale: 11, opacity: 0.3 });
    const bounds = { west: 114.3, south: 30.5, east: 114.32, north: 30.52 };
    const geo = wind.createGeoSlice(bounds, 25);
    expect(geo.source).toBe(wind);
    expect(geo.nx).toBe(48);
    expect(geo.ny).toBe(27);
    expect(geo.speedScale).toBe(11);
    expect(geo.opacity).toBe(0.3);
    expect(geo.bounds).toEqual(bounds);
    expect(geo.heightM).toBe(25);
    // 显式 options 覆盖继承值
    const geo2 = wind.createGeoSlice(bounds, 0, { speedScale: 3, opacity: 0.9 });
    expect(geo2.speedScale).toBe(3);
    expect(geo2.opacity).toBe(0.9);
    expect(() => geo.destroy()).not.toThrow();
    expect(() => geo2.destroy()).not.toThrow();
  });
});

// ── 4. CfdGeoSlice ──────────────────────────────────────────────────────────

describe('CfdGeoSlice：贴地几何 / 映射 / GPU 资源', () => {
  const BOUNDS = { west: 114.30, south: 30.54, east: 114.32, north: 30.56 };
  const NX = 16;
  const NY = 12;

  it('CfdGeoSlice(null) 构造 + prepare + execute + destroy 不抛', () => {
    const geo = new CfdGeoSlice(null);
    expect(geo.nx).toBe(2);
    expect(geo.ny).toBe(2);
    expect(geo.source).toBeNull();
    expect(() => geo.prepare()).not.toThrow();
    expect(() => geo.execute({} as GPUCommandEncoder, {} as GPUTextureView, 0)).not.toThrow();
    expect(geo.positions.length).toBe(0);
    expect(geo.texture).toBeNull();
    expect(() => geo.destroy()).not.toThrow();
    expect(() => geo.destroy()).not.toThrow(); // 幂等
  });

  it.each([0, 150, 300])('几何：顶点数 = nx×ny、全有限、精确贴地 heightM=%i（±0.01 m）、索引 = (nx−1)(ny−1)×6', (heightM) => {
    const h = makeHarness();
    const wind = new CfdWindField(h.ctx, { nx: NX, ny: NY });
    const geo = new CfdGeoSlice(h.ctx, { source: wind, bounds: BOUNDS, heightM });
    geo.prepare();
    expect(geo.positions.length).toBe(NX * NY * 3);
    const idx = buf(h, 'CfdGeoSlice.Indices')!;
    expect(idx.size).toBe((NX - 1) * (NY - 1) * 6 * 4);
    const vb = buf(h, 'CfdGeoSlice.Vertices')!;
    expect(vb.size).toBe(NX * NY * 5 * 4); // [x, y, z, u, v]
    expect(writes(h, 'CfdGeoSlice.Vertices')[0].f32.length).toBe(NX * NY * 5);

    for (let i = 0; i < NX * NY; i++) {
      const p = geo.positions;
      expect(Number.isFinite(p[i * 3]) && Number.isFinite(p[i * 3 + 1]) && Number.isFinite(p[i * 3 + 2])).toBe(true);
      const hgt = vertexHeightM(geo, i);
      expect(Math.abs(hgt - heightM)).toBeLessThan(0.01);
      // 与 ecefFromLonLatHeight(lon, lat, heightM) 逐位一致
      const [lon, lat] = geo.cellToLonLat(i % NX, Math.floor(i / NX));
      const ref: [number, number, number] = [0, 0, 0];
      ecefFromLonLatHeight(lon, lat, heightM, ref);
      expect(p[i * 3] - ref[0]).toBe(0);
      expect(p[i * 3 + 1] - ref[1]).toBe(0);
      expect(p[i * 3 + 2] - ref[2]).toBe(0);
    }
    // 顶点 uv = 纹素中心：格 (0,0) → (0.5/nx, 0.5/ny)，格 (nx−1, ny−1) → ((nx−0.5)/nx, (ny−0.5)/ny)
    // （上传值是 f32，按 Math.fround 精确比对——toBeCloseTo 9 位对 f32 存储值过严）
    const v = writes(h, 'CfdGeoSlice.Vertices')[0].f32;
    expect(v[3]).toBe(Math.fround(0.5 / NX));
    expect(v[4]).toBe(Math.fround(0.5 / NY));
    const last = (NX * NY - 1) * 5;
    expect(v[last + 3]).toBe(Math.fround((NX - 0.5) / NX));
    expect(v[last + 4]).toBe(Math.fround((NY - 0.5) / NY));
    geo.destroy();
    wind.destroy();
  });

  it('bounds 经纬度 ↔ 格子索引：四角精确、中心 (nx−1)/2、往返一致', () => {
    const geo = new CfdGeoSlice(null, { bounds: BOUNDS, source: new CfdWindField(null, { nx: NX, ny: NY }) });
    // 经纬度往返有 f64 舍入（~1e-12），统一 8 位小数容差
    expect(geo.cellToLonLat(0, 0)).toEqual([BOUNDS.west, BOUNDS.south]);
    expect(geo.cellToLonLat(NX - 1, 0)[0]).toBeCloseTo(BOUNDS.east, 8);
    expect(geo.cellToLonLat(0, NY - 1)[1]).toBeCloseTo(BOUNDS.north, 8);
    const [neLon, neLat] = geo.cellToLonLat(NX - 1, NY - 1);
    expect(neLon).toBeCloseTo(BOUNDS.east, 8);
    expect(neLat).toBeCloseTo(BOUNDS.north, 8);
    const [cx, cy] = geo.lonLatToCell((BOUNDS.west + BOUNDS.east) / 2, (BOUNDS.south + BOUNDS.north) / 2);
    expect(cx).toBeCloseTo((NX - 1) / 2, 8);
    expect(cy).toBeCloseTo((NY - 1) / 2, 8);
    for (const [ix, iy] of [[0, 0], [3, 7], [NX - 1, 2], [5, NY - 1]]) {
      const [lon, lat] = geo.cellToLonLat(ix, iy);
      const [fx, fy] = geo.lonLatToCell(lon, lat);
      expect(fx).toBeCloseTo(ix, 8);
      expect(fy).toBeCloseTo(iy, 8);
    }
    // 越界不钳
    expect(geo.lonLatToCell(BOUNDS.east + 0.01, 0)[0]).toBeGreaterThan(NX - 1);
    geo.destroy();
  });

  it('GPU 资源：rgba32float [nx, ny] 纹理（16 B 纹素 = vec4<f32>，TEXTURE_BINDING|COPY_DST）、无特性时 unfilterable/最近邻、96 B UBO、alpha 混合、无剔除', () => {
    const h = makeHarness();
    const wind = new CfdWindField(h.ctx, { nx: NX, ny: NY });
    const geo = new CfdGeoSlice(h.ctx, { source: wind, bounds: BOUNDS, speedScale: 9, opacity: 0.55, color: [0.1, 0.2, 0.3] });
    geo.prepare();
    const tex = h.textures.find((t) => t.label === 'CfdGeoSlice.MacroTex')!;
    // copyBufferToTexture 按目标格式自身纹素布局解读字节、不做转换：纹素必须与
    // _bufMacro 的 vec4<f32> 同为 16 B（rgba16float 是 8 B 的 4×f16 → 静默乱码）
    const TEXEL_BYTES: Record<string, number> = { rgba8unorm: 4, r32float: 4, rgba16float: 8, rgba32float: 16 };
    expect(tex.desc.format).toBe('rgba32float');
    expect(TEXEL_BYTES[tex.desc.format as string]).toBe(16);
    expect(Array.from(tex.desc.size as Iterable<number>)).toEqual([NX, NY, 1]);
    expect(tex.desc.usage! & TEX_TEXTURE_BINDING).toBeTruthy();
    expect(tex.desc.usage! & TEX_COPY_DST).toBeTruthy();
    expect(geo.texture).toBeDefined();
    expect(geo.filterable).toBe(false);
    expect(buf(h, 'CfdGeoSlice.Uniforms')!.size).toBe(96);
    const bgl = h.bgls.find((b) => b.label === 'CfdGeoSlice.BGL')!;
    expect(bgl.entries.map((e) => e.binding)).toEqual([0, 1, 2]);
    expect(bgl.entries[0].buffer?.type).toBe('uniform');
    expect(bgl.entries[0].visibility! & STAGE_VERTEX).toBeTruthy();
    expect(bgl.entries[1].texture).toEqual({ sampleType: 'unfilterable-float' });
    expect(bgl.entries[2].sampler).toEqual({ type: 'non-filtering' });
    const bg = h.bindGroups.find((b) => b.label === 'CfdGeoSlice.BindGroup')!;
    expect(bg.entries.map((e) => e.binding)).toEqual([0, 1, 2]);
    expect(h.samplers[0].magFilter).toBe('nearest');
    expect(h.samplers[0].minFilter).toBe('nearest');
    const pipe = h.renderPipelines.find((p) => p.label === 'CfdGeoSlice.Pipeline')!;
    expect((pipe.fragment as GPUFragmentState).targets![0].format).toBe('bgra8unorm');
    const blend = (pipe.fragment as GPUFragmentState).targets![0].blend!;
    expect(blend.color).toEqual({ srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    expect(blend.alpha).toEqual({ srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    expect(pipe.primitive?.topology).toBe('triangle-list');
    expect(pipe.primitive?.cullMode).toBe('none');
    const vb = (pipe.vertex as GPUVertexState).buffers![0];
    expect(vb.arrayStride).toBe(20);
    expect(vb.attributes![0]).toEqual({ shaderLocation: 0, offset: 0, format: 'float32x3' });
    expect(vb.attributes![1]).toEqual({ shaderLocation: 1, offset: 12, format: 'float32x2' });
    expect(h.modules.some((m) => m === CFD_GEO_SLICE_WGSL)).toBe(true);
    geo.destroy();
    wind.destroy();
  });

  it('有 float32-filterable 特性时：BGL texture float / sampler filtering、线性采样（格间双线性插值）', () => {
    const h = makeHarness(true);
    const wind = new CfdWindField(h.ctx, { nx: 8, ny: 8 });
    const geo = new CfdGeoSlice(h.ctx, { source: wind, bounds: BOUNDS });
    geo.prepare();
    expect(geo.filterable).toBe(true);
    const bgl = h.bgls.find((b) => b.label === 'CfdGeoSlice.BGL')!;
    expect(bgl.entries[1].texture).toEqual({ sampleType: 'float' });
    expect(bgl.entries[2].sampler).toEqual({ type: 'filtering' });
    expect(h.samplers[0].magFilter).toBe('linear');
    expect(h.samplers[0].minFilter).toBe('linear');
    expect(h.samplers[0].addressModeU).toBe('clamp-to-edge');
    expect(h.textures.find((t) => t.label === 'CfdGeoSlice.MacroTex')!.desc.format).toBe('rgba32float');
    geo.destroy();
    wind.destroy();
  });

  it('execute：先 copyBufferToTexture(bytesPerRow=行距×16) 再 drawIndexed(索引数)；UBO = viewProj + color + (speedScale, opacity)；无相机不画', () => {
    const h = makeHarness();
    const wind = new CfdWindField(h.ctx, { nx: 17, ny: 9 }); // stride 32 ≠ nx → 行距必须来自 wind
    wind.prepare(); // _bufMacro 在 prepare 时才创建（copyMacroToTexture 的源）
    const geo = new CfdGeoSlice(h.ctx, { source: wind, bounds: BOUNDS, heightM: 10, speedScale: 6, opacity: 0.45 });
    const target = {} as GPUTextureView;
    geo.execute(h.encoder, target, 0); // 无相机：资源已建但不画、不拷
    expect(h.renderPasses).toBe(0);
    expect(h.copies.length).toBe(0);
    expect(buf(h, 'CfdGeoSlice.Vertices')).toBeDefined();

    const cam = fakeCamera();
    geo.updateCamera(cam);
    geo.execute(h.encoder, target, 1);
    expect(h.copies.length).toBe(1);
    expect(h.copies[0].bytesPerRow).toBe(32 * 16);
    expect(h.copies[0].rowsPerImage).toBe(9);
    expect(Array.from(h.copies[0].size)).toEqual([17, 9, 1]);
    expect(h.copies[0].texture!.label).toBe('CfdGeoSlice.MacroTex');
    expect(h.renderPasses).toBe(1);
    expect(h.draws).toEqual([(17 - 1) * (9 - 1) * 6]);
    const u = lastWrite(h, 'CfdGeoSlice.Uniforms').f32;
    expect(u.length).toBe(24);
    expect(Array.from(u.subarray(0, 16))).toEqual(Array.from(cam.viewProjectionMatrix.values));
    expect(Array.from(u.subarray(16, 20))).toEqual([Math.fround(0.22), Math.fround(0.25), Math.fround(0.30), 1]);
    expect(Array.from(u.subarray(20, 24))).toEqual([6, Math.fround(0.45), 0, 0]);
    // 公共字段改动即时生效
    geo.speedScale = 2;
    geo.opacity = 0.1;
    geo.execute(h.encoder, target, 2);
    const u2 = lastWrite(h, 'CfdGeoSlice.Uniforms').f32;
    expect(Array.from(u2.subarray(20, 22))).toEqual([2, Math.fround(0.1)]);
    expect(h.copies.length).toBe(2);
    geo.show = false;
    geo.execute(h.encoder, target, 3);
    expect(h.copies.length).toBe(2);
    geo.destroy();
    wind.destroy();
    expect(h.textures.every((t) => t.destroy.mock.calls.length === 1)).toBe(true);
  });

  it('setTargetFormat：只重建管线（bind group / BGL / buffer 不动），同格式幂等', () => {
    const h = makeHarness();
    const wind = new CfdWindField(h.ctx, { nx: 8, ny: 8 });
    const geo = new CfdGeoSlice(h.ctx, { source: wind, bounds: BOUNDS });
    geo.prepare();
    expect(h.renderPipelines.length).toBe(1);
    const bgCount = h.bindGroups.length;
    const bglCount = h.bgls.length;
    const bufCount = h.buffers.length;
    geo.setTargetFormat('rgba16float');
    geo.prepare();
    expect(h.renderPipelines.length).toBe(2);
    expect((h.renderPipelines[1].fragment as GPUFragmentState).targets![0].format).toBe('rgba16float');
    expect(h.bindGroups.length).toBe(bgCount);
    expect(h.bgls.length).toBe(bglCount);
    expect(h.buffers.length).toBe(bufCount);
    geo.setTargetFormat('rgba16float');
    geo.prepare();
    expect(h.renderPipelines.length).toBe(2);
    geo.destroy();
    wind.destroy();
  });

  it('setBounds / setHeightM：旧顶点 buffer 销毁、下次 prepare 按新值重建（索引不动）；非法入参抛错且状态不变', () => {
    const h = makeHarness();
    const wind = new CfdWindField(h.ctx, { nx: 8, ny: 6 });
    const geo = new CfdGeoSlice(h.ctx, { source: wind, bounds: BOUNDS, heightM: 5 });
    geo.prepare();
    const vb0 = buf(h, 'CfdGeoSlice.Vertices')!;
    const ib0 = buf(h, 'CfdGeoSlice.Indices')!;
    const p0 = Array.from(geo.positions.slice(0, 3));

    const NEW = { west: 116.3, south: 39.8, east: 116.4, north: 39.9 };
    geo.setBounds(NEW);
    expect(vb0.destroyed).toBe(true);
    expect(geo.positions.length).toBe(0);
    expect(ib0.destroyed).toBe(false);
    geo.prepare();
    const vb1 = buf(h, 'CfdGeoSlice.Vertices')!; // buf() 取最后一个：旧 buffer 销毁后仍在记录里
    expect(buffers(h, 'CfdGeoSlice.Vertices').length).toBe(2);
    expect(vb1).not.toBe(vb0);
    expect(vb1.destroyed).toBe(false);
    expect(Array.from(geo.positions.slice(0, 3))).not.toEqual(p0);
    const ref: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight(NEW.west, NEW.south, 5, ref);
    expect(Array.from(geo.positions.slice(0, 3))).toEqual(ref);
    expect(buf(h, 'CfdGeoSlice.Indices')).toBe(ib0);
    expect(buffers(h, 'CfdGeoSlice.Indices').length).toBe(1); // 索引不重建
    expect(geo.bounds).toEqual(NEW);

    geo.setHeightM(120);
    expect(vb1.destroyed).toBe(true);
    geo.prepare();
    expect(buffers(h, 'CfdGeoSlice.Vertices').length).toBe(3);
    expect(geo.heightM).toBe(120);
    for (let i = 0; i < 8 * 6; i += 7) {
      expect(Math.abs(vertexHeightM(geo, i) - 120)).toBeLessThan(0.01);
    }
    // 同高度重复设置 → 也重建（值相同，无害）；非法值抛错不改状态
    const before = geo.bounds;
    expect(() => geo.setBounds({ west: 1, south: 0, east: 1, north: 1 })).toThrow(/west < east/);
    expect(() => geo.setBounds({ west: 0, south: 0, east: 1, north: Number.NaN })).toThrow(/有限数/);
    expect(() => geo.setBounds({ west: 0, south: 0, east: 181, north: 1 })).toThrow(/经纬度范围/);
    expect(() => geo.setHeightM(Number.POSITIVE_INFINITY)).toThrow(/有限数/);
    expect(geo.bounds).toEqual(before);
    expect(geo.heightM).toBe(120);
    expect(() => new CfdGeoSlice(null, { bounds: { west: 2, south: 0, east: 1, north: 1 } })).toThrow(/west < east/);
    expect(() => new CfdGeoSlice(null, { heightM: Number.NaN })).toThrow(/有限数/);
    geo.destroy();
    wind.destroy();
  });
});

// ── 5. WGSL 文本 / uniform 布局守卫 ──────────────────────────────────────────

describe('WGSL：贴地切片采纹理、全屏切片 uv→NDC 翻转保留、uniform struct 布局稳定', () => {
  it('CFD_GEO_SLICE_WGSL：textureSampleLevel + @binding(1) var macroTex : texture_2d<f32> + viewProj 投影', () => {
    expect(CFD_GEO_SLICE_WGSL).toContain('@group(0) @binding(1) var macroTex : texture_2d<f32>;');
    expect(CFD_GEO_SLICE_WGSL).toContain('@group(0) @binding(2) var macroSampler : sampler;');
    expect(CFD_GEO_SLICE_WGSL).toContain('textureSampleLevel(macroTex, macroSampler, in.uv, 0.0)');
    expect(CFD_GEO_SLICE_WGSL).toContain('geo.viewProj * vec4<f32>(position, 1.0)');
    expect(CFD_GEO_SLICE_WGSL).not.toContain('storage'); // 不读 storage buffer
    // 色带 / 固壁 / alpha 公式与全屏切片同款
    for (const s of [CFD_SLICE_RENDER_WGSL, CFD_GEO_SLICE_WGSL]) {
      expect(s).toContain('clamp(1.5 - abs(4.0 * c - 3.0), 0.0, 1.0)');
      expect(s).toContain('clamp(0.25 + spd * 0.75, 0.0, 1.0)');
      expect(s).toContain('if (m.w > 0.5)');
    }
    expect(CFD_SLICE_RENDER_WGSL).toContain('1.0 - uv.y * 2.0'); // 全屏 uv→NDC 竖直翻转
    expect(CFD_SLICE_RENDER_WGSL).not.toContain('@compute');    // 全屏切片不含 compute 入口
  });

  it('三个 uniform struct（LbmParams / CfdSliceUniforms / CfdGeoUniforms）两种 vec2 对齐规则下布局一致', () => {
    for (const [wgsl, name, size] of [
      [LBM_D2Q9_STEP_WGSL, 'LbmParams', 32],
      [CFD_SLICE_RENDER_WGSL, 'CfdSliceUniforms', 32],
      [CFD_GEO_SLICE_WGSL, 'CfdGeoUniforms', 96],
    ] as const) {
      const defs = collectWgslDefs(blankWgslComments(wgsl));
      const def = structDef(defs, name);
      const sens = ruleSensitivity(def, defs);
      expect(isRuleSensitive(sens), `${name} 规则敏感：${JSON.stringify(sens.offsetMembers)}`).toBe(false);
      expect(sens.layouts.current.size).toBe(size);
    }
    const geoDefs = collectWgslDefs(blankWgslComments(CFD_GEO_SLICE_WGSL));
    const geoLayout = ruleSensitivity(structDef(geoDefs, 'CfdGeoUniforms'), geoDefs).layouts.current;
    expect(geoLayout.offsets).toEqual({ viewProj: 0, color: 64, params: 80 });
  });
});
