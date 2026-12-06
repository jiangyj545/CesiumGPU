import { beforeAll, describe, expect, it } from 'vitest';
import {
  HALF_NEIGHBOR_OFFSETS,
  SPH_DEPTH_FORMAT,
  SPH_EARTH_RADIUS_M,
  SPH_FLUID_WGSL,
  SPH_INSTANCE_BYTES,
  SPH_PASS_UNIFORM_BYTES,
  SPH_QUAD_CORNERS,
  SphFluid,
  SphFluidPass,
  UniformNeighborGrid,
  cellIndexOf,
  decodeCellIndex,
  gridDims,
  latticeFill,
  poly6Kernel,
  poly6LatticeSum,
  spikyGradientMagnitude,
  sphFrameFromMatrix,
  sphLocalToEcef,
} from '../../src/effect/SphFluid';
import type { SphFrame, Vec3 } from '../../src/effect/SphFluid';
import { Transforms } from '../../src/math/Transforms';
import { Cartesian3 } from '../../src/math/Cartesian3';
import type { Context } from '../../src/renderer/Context';
import type { Camera } from '../../src/scene/Camera';
import {
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  ruleSensitivity,
  structDef,
} from '../shaders/wgslUniformLayout';

/**
 * 包 K — SPH 流体（PBF 确定性 CPU 求解器 + 实例化公告板球 pass）测试：
 *   1. 核函数 / 格点填充 / 网格索引 / 邻居搜索（纯函数 + 暴力对拍）；
 *   2. 求解器：确定性、无 NaN、箱内、障碍、静水密度、溃坝质心、动能衰减、单侧约束、限幅、入参校验、stats；
 *   3. 渲染 pass：WGSL 入口点 IO 守卫（真机编译期错误盲区）、UBO 全 vec4 两种对齐规则一致、
 *      记录型假 device 下的资源 / render pass 深度附件 / 实例上传 / UBO 内容 / resize 重建深度 / destroy 幂等。
 * 全部 CPU，无 WebGPU 依赖（假 device 范式照 tests/effects/effectsPack.spec.ts）。
 */

// ── node 环境无 WebGPU 全局枚举：取规范真值注入 ────────────────────────────────
const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;
const BUF_COPY_DST = 0x08;
const BUF_VERTEX = 0x20;
const BUF_UNIFORM = 0x40;
const TEX_RENDER_ATTACHMENT = 0x10;

interface BufRec {
  label: string;
  size: number;
  usage: number;
  destroyed: boolean;
}
interface TexRec {
  label: string;
  desc: GPUTextureDescriptor;
  destroyed: boolean;
  views: { label: string | undefined }[];
}
interface WriteRec {
  label: string;
  offset: number;
  f32: Float32Array;
}
interface PassRec {
  pipeline: unknown;
  bindGroups: unknown[];
  vertexBuffers: unknown[];
  draws: number[];
  ended: boolean;
}
interface RenderPassDesc {
  label: string;
  colorAttachments: { loadOp: GPULoadOp; view: GPUTextureView | GPUTexture }[];
  depth?: {
    view: { label: string | undefined } | null;
    depthLoadOp?: GPULoadOp;
    depthClearValue?: number;
    depthStoreOp?: GPUStoreOp;
  };
}
interface MockHarness {
  ctx: Context;
  buffers: BufRec[];
  textures: TexRec[];
  writes: WriteRec[];
  modules: string[];
  bgls: { label: string | undefined; entries: GPUBindGroupLayoutEntry[] }[];
  renderPipelines: GPURenderPipelineDescriptor[];
  encoder: GPUCommandEncoder;
  renderPassDescs: RenderPassDesc[];
  passes: PassRec[];
}

/** 记录型桩 device：buffer / texture / module / BGL / 管线 / render pass（含深度附件、draw 实参）全部留痕。 */
function makeHarness(): MockHarness {
  const h: MockHarness = {
    ctx: null as unknown as Context,
    buffers: [],
    textures: [],
    writes: [],
    modules: [],
    bgls: [],
    renderPipelines: [],
    encoder: null as unknown as GPUCommandEncoder,
    renderPassDescs: [],
    passes: [],
  };
  const device = {
    createBuffer: (desc: GPUBufferDescriptor): GPUBuffer => {
      const b: BufRec = { label: desc.label ?? '', size: desc.size, usage: desc.usage, destroyed: false };
      h.buffers.push(b);
      return {
        label: desc.label,
        destroy: () => { b.destroyed = true; },
      } as unknown as GPUBuffer;
    },
    createTexture: (desc: GPUTextureDescriptor): GPUTexture => {
      const rec: TexRec = { label: desc.label ?? '', desc, destroyed: false, views: [] };
      h.textures.push(rec);
      return {
        label: desc.label,
        createView: (v?: GPUTextureViewDescriptor) => {
          const view = { label: v?.label ?? `${desc.label}.View` };
          rec.views.push(view);
          return view as GPUTextureView;
        },
        destroy: () => { rec.destroyed = true; },
      } as unknown as GPUTexture;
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
      return { label: desc.label, getBindGroupLayout: () => Array.from(desc.bindGroupLayouts)[0] } as unknown as GPUPipelineLayout;
    },
    createRenderPipeline: (desc: GPURenderPipelineDescriptor): GPURenderPipeline => {
      h.renderPipelines.push(desc);
      return { label: desc.label ?? '' } as unknown as GPURenderPipeline;
    },
    createBindGroup: () => ({ label: 'BG' }) as unknown as GPUBindGroup,
    queue: {
      writeBuffer: (buffer: { label?: string }, offset: number, data: Float32Array, dataOffset = 0, size?: number) => {
        const n = size ?? (data.length - dataOffset);
        h.writes.push({ label: buffer.label ?? '', offset, f32: data.slice(dataOffset, dataOffset + n) });
      },
    },
    features: { has: () => false },
  };
  h.encoder = {
    beginRenderPass: (desc: GPURenderPassDescriptor) => {
      const d = desc.depthStencilAttachment;
      h.renderPassDescs.push({
        label: desc.label ?? '',
        colorAttachments: Array.from(desc.colorAttachments).map((a) => ({ loadOp: a!.loadOp, view: a!.view })),
        depth: d
          ? {
              view: d.view as unknown as { label: string | undefined },
              depthLoadOp: d.depthLoadOp,
              depthClearValue: d.depthClearValue,
              depthStoreOp: d.depthStoreOp,
            }
          : undefined,
      });
      const rec: PassRec = { pipeline: null, bindGroups: [], vertexBuffers: [], draws: [], ended: false };
      h.passes.push(rec);
      return {
        setPipeline: (p: unknown) => { rec.pipeline = p; },
        setBindGroup: (_i: number, bg: unknown) => { rec.bindGroups.push(bg); },
        setVertexBuffer: (_i: number, vb: unknown) => { rec.vertexBuffers.push(vb); },
        draw: (n: number, inst: number) => { rec.draws.push(n, inst); },
        end: () => { rec.ended = true; },
      } as unknown as GPURenderPassEncoder;
    },
  } as unknown as GPUCommandEncoder;
  h.ctx = {
    initialized: true,
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 640,
    drawingBufferHeight: 360,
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
function fakeCamera(): Camera {
  const values = new Float32Array(16);
  for (let i = 0; i < 16; i++) values[i] = i * 0.25 + 0.5;
  const proj = new Float32Array(16);
  proj[10] = -1.01;
  proj[14] = -0.0505;
  proj[11] = -1;
  proj[0] = 1.5;
  proj[5] = 2.4;
  return {
    viewProjectionMatrix: { values },
    projectionMatrix: { values: proj },
    position: { x: 0.3, y: 0.4, z: 0.5 },
    right: { x: 1, y: 0, z: 0 },
    up: { x: 0, y: 0, z: 1 },
    direction: { x: 0, y: 1, z: 0 },
    frustum: { fovy: 2 * Math.atan(0.5), fov: 1, aspectRatio: 16 / 9, near: 0.01, far: 10 },
  } as unknown as Camera;
}
function sameBytes(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false;
  return true;
}
/** 确定性 LCG（Numerical Recipes 常数），[0, 1)。 */
function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s >>> 8) / 16777216;
  };
}
function frameAt(lonDeg: number, latDeg: number): SphFrame {
  const o: Vec3 = [0, 0, 0];
  // 与页面同款：椭球面归一化 ECEF 作原点，基向量取引擎 Transforms.eastNorthUpToFixedFrame 的列
  ecef(lonDeg, latDeg, o);
  const m = Transforms.eastNorthUpToFixedFrame(new Cartesian3(o[0] * SPH_EARTH_RADIUS_M, o[1] * SPH_EARTH_RADIUS_M, o[2] * SPH_EARTH_RADIUS_M));
  return sphFrameFromMatrix(o, m);
}
/** WGS84 椭球面归一化 ECEF（f64，足够测试用；页面用引擎 ecefFromLonLatHeight）。 */
function ecef(lonDeg: number, latDeg: number, out: Vec3): Vec3 {
  const a = 6378137.0;
  const e2 = 1 - (6356752.3142 / a) ** 2;
  const lon = lonDeg * Math.PI / 180;
  const lat = latDeg * Math.PI / 180;
  const n = 1 / Math.sqrt(1 - e2 * Math.sin(lat) ** 2);
  out[0] = n * Math.cos(lat) * Math.cos(lon);
  out[1] = n * Math.cos(lat) * Math.sin(lon);
  out[2] = n * (1 - e2) * Math.sin(lat);
  return out;
}

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: TEX_RENDER_ATTACHMENT };
  g.GPUShaderStage ??= { VERTEX: STAGE_VERTEX, FRAGMENT: STAGE_FRAGMENT, COMPUTE: 4 };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: BUF_COPY_DST, INDEX: 0x10, VERTEX: BUF_VERTEX, UNIFORM: BUF_UNIFORM, STORAGE: 0x80 };
});

// ── 1. 核函数 ──────────────────────────────────────────────────────────────

describe('核函数：poly6 / spiky / 理想格子归一化', () => {
  it('poly6 在 ℝ³ 上积分为 1（球坐标 Simpson 数值积分）、r ≥ h 为 0、随 r 单调不增', () => {
    for (const h of [0.5, 1, 1.21]) {
      // ∫_0^h 4π r² W(r) dr
      const N = 4000;
      let sum = 0;
      for (let k = 0; k <= N; k++) {
        const r = (h * k) / N;
        const f = 4 * Math.PI * r * r * poly6Kernel(r, h);
        const wgt = k === 0 || k === N ? 1 : (k % 2 === 0 ? 2 : 4);
        sum += wgt * f;
      }
      const integral = (sum * h) / (3 * N);
      expect(Math.abs(integral - 1)).toBeLessThan(2e-3);
      expect(poly6Kernel(h, h)).toBe(0);
      expect(poly6Kernel(h * 1.5, h)).toBe(0);
      let prev = Infinity;
      for (let k = 0; k <= 20; k++) {
        const w = poly6Kernel((h * k) / 20, h);
        expect(w).toBeLessThanOrEqual(prev);
        prev = w;
      }
    }
    expect(poly6Kernel(0, 1)).toBeCloseTo(315 / (64 * Math.PI), 12);
    expect(() => poly6Kernel(-1, 1)).toThrow(/r 须为/);
    expect(() => poly6Kernel(0, 0)).toThrow(/h 须为/);
    expect(() => poly6Kernel(Number.NaN, 1)).toThrow(/r 须为/);
  });

  it('spiky 梯度模长：r = 0 处 45/(π h⁴)、r ≥ h 为 0、随 r 单调不增', () => {
    const h = 0.8;
    expect(spikyGradientMagnitude(0, h)).toBeCloseTo(45 / (Math.PI * h ** 4), 12);
    expect(spikyGradientMagnitude(h, h)).toBe(0);
    expect(spikyGradientMagnitude(2 * h, h)).toBe(0);
    let prev = Infinity;
    for (let k = 0; k <= 20; k++) {
      const g = spikyGradientMagnitude((h * k) / 20, h);
      expect(g).toBeLessThanOrEqual(prev);
      prev = g;
    }
    expect(() => spikyGradientMagnitude(1, -1)).toThrow(/h 须为/);
  });

  it('理想立方格子 ΣW ≈ 1/Δ³（连续极限）±2%：poly6LatticeSum × Δ³ 在 spacing = 0.55h 时 ≈ 0.986', () => {
    for (const h of [0.5, 1, 1.4108]) {
      const s = poly6LatticeSum(h, 0.55 * h) * (0.55 * h) ** 3;
      expect(Math.abs(s - 1)).toBeLessThan(0.02);
    }
    // spacing = 0.55h 时 h 内恰有 27 个格点（1 + 6 + 12 + 8）：与逐点求和一致
    const h = 1;
    const d = 0.55;
    let brute = 0;
    let points = 0;
    for (let a = -3; a <= 3; a++) for (let b = -3; b <= 3; b++) for (let c = -3; c <= 3; c++) {
      const r = Math.hypot(a, b, c) * d;
      if (r < h) { brute += poly6Kernel(r, h); points++; }
    }
    expect(points).toBe(27);
    expect(poly6LatticeSum(h, d)).toBeCloseTo(brute, 14);
    expect(() => poly6LatticeSum(1, 0)).toThrow(/spacing 须为/);
    expect(() => poly6LatticeSum(Number.NaN, 1)).toThrow(/h 须为/);
  });
});

// ── 2. 格点填充 / 网格索引 / 邻居搜索 ───────────────────────────────────────

describe('格点填充 latticeFill / 网格索引 / UniformNeighborGrid', () => {
  it('latticeFill：恰好 count 个、各向同性间距、落在盒内、水柱包围盒 ≈ 8×12×7（一个间距以内）', () => {
    for (const n of [1, 7, 2000, 4000, 8000, 12345]) {
      const f = latticeFill([0, 0, 0], [8, 12, 7], n);
      expect(f.positions.length).toBe(n * 3);
      expect(f.dims[0] * f.dims[1] * f.dims[2]).toBeGreaterThanOrEqual(n);
      if (n >= 100) expect(f.dims[0] * f.dims[1] * f.dims[2] - n).toBeLessThan(f.dims[0] * f.dims[1]); // 顶层最多一层
      let xmax = 0, ymax = 0, zmax = 0;
      for (let i = 0; i < n; i++) {
        const x = f.positions[i * 3], y = f.positions[i * 3 + 1], z = f.positions[i * 3 + 2];
        expect(x).toBeGreaterThan(0); expect(x).toBeLessThanOrEqual(8);
        expect(y).toBeGreaterThan(0); expect(y).toBeLessThanOrEqual(12);
        expect(z).toBeGreaterThan(0); expect(z).toBeLessThanOrEqual(7);
        xmax = Math.max(xmax, x); ymax = Math.max(ymax, y); zmax = Math.max(zmax, z);
      }
      // 格点居中于格子：首粒子 = ½Δ
      expect(f.positions[0]).toBeCloseTo(f.spacing * 0.5, 12);
      expect(f.positions[1]).toBeCloseTo(f.spacing * 0.5, 12);
      if (n >= 2000) {
        // 格点居中于格子：包围盒 = (nx − ½)Δ ≥ 盒边 − 1.5Δ
        expect(xmax).toBeGreaterThan(8 - 1.5 * f.spacing);
        expect(ymax).toBeGreaterThan(12 - 1.5 * f.spacing);
        expect(zmax).toBeGreaterThan(7 - 1.5 * f.spacing);
      }
    }
    expect(() => latticeFill([0, 0, 0], [0, 12, 7], 10)).toThrow(/min < max/);
    expect(() => latticeFill([0, 0, 0], [8, 12, 7], 0)).toThrow(/count 须为/);
    expect(() => latticeFill([0, 0, 0], [8, 12, 7], 2.5)).toThrow(/count 须为/);
  });

  it('latticeFill 确定性且按 x→y→z 顺序填充：大 count 的前缀与小 count 完全一致', () => {
    const a = latticeFill([0, 0, 0], [8, 12, 7], 3000);
    const b = latticeFill([0, 0, 0], [8, 12, 7], 3000);
    expect(sameBytes(a.positions, b.positions)).toBe(true);
    const c = latticeFill([0, 0, 0], [8, 12, 7], 2000);
    // 两档间距不同（各取各的最小超出），不能直接比前缀；同 count 同参则逐位相同，间距 > 0 且各向同性
    expect(a.spacing).toBeGreaterThan(0);
    expect(c.spacing).toBeGreaterThan(0);
    const p = a.positions;
    for (let i = 1; i < 3000; i++) {
      // x 最快：同一行内 x 递增
      if (p[i * 3 + 1] === p[(i - 1) * 3 + 1] && p[i * 3 + 2] === p[(i - 1) * 3 + 2]) {
        expect(p[i * 3]).toBeGreaterThan(p[(i - 1) * 3]);
      }
    }
  });

  it('网格索引往返：cellIndexOf ↔ decodeCellIndex；越界钳到边缘格；gridDims 尺寸', () => {
    const dims = gridDims([24, 12, 10], 1.2103);
    expect(dims.gx).toBe(20);
    expect(dims.gy).toBe(10);
    expect(dims.gz).toBe(9);
    expect(dims.cells).toBe(22 * 12 * 11);
    const rnd = lcg(11);
    for (let k = 0; k < 500; k++) {
      const x = rnd() * 24, y = rnd() * 12, z = rnd() * 10;
      const idx = cellIndexOf(x, y, z, 1.2103, dims);
      const [cx, cy, cz] = decodeCellIndex(idx, dims);
      expect(cx).toBe(Math.floor(x / 1.2103));
      expect(cy).toBe(Math.floor(y / 1.2103));
      expect(cz).toBe(Math.min(8, Math.floor(z / 1.2103)));
      // 格中心与位置的距离 ≤ 半个对角线
      expect(Math.hypot((cx + 0.5) * 1.2103 - x, (cy + 0.5) * 1.2103 - y, (cz + 0.5) * 1.2103 - z)).toBeLessThan(1.2103 * Math.sqrt(3) / 2 + 1e-9);
    }
    // 越界钳位
    expect(decodeCellIndex(cellIndexOf(-5, 100, 3, 1.2103, dims), dims)).toEqual([0, 9, 2]);
    expect(decodeCellIndex(cellIndexOf(1e9, 0, 0, 1.2103, dims), dims)).toEqual([19, 0, 0]);
    expect(() => decodeCellIndex(dims.cells, dims)).toThrow(/index 须为/);
    expect(() => gridDims([0, 1, 1], 1)).toThrow(/box 须为/);
    expect(() => gridDims([1, 1, 1], 0)).toThrow(/h 须为/);
    expect(gridDims([0.1, 0.1, 0.1], 1).gx).toBe(1);
  });

  it('UniformNeighborGrid.build：邻居对与暴力 O(N²) 对拍一致、每对恰好一次、邻居数对称', () => {
    const rnd = lcg(5);
    const n = 300;
    const pos = new Float64Array(n * 3);
    for (let i = 0; i < n * 3; i++) pos[i] = rnd() * 3;
    const h = 0.5;
    const dims = gridDims([3, 3, 3], h);
    const grid = new UniformNeighborGrid(dims, h, n);
    const pairs = grid.build(pos, n);
    const key = (a: number, b: number): string => (a < b ? `${a},${b}` : `${b},${a}`);
    const got = new Set<string>();
    for (let k = 0; k < pairs; k++) {
      const a = grid.sorted[grid.pairI[k]];
      const b = grid.sorted[grid.pairJ[k]];
      expect(a).not.toBe(b);
      expect(got.has(key(a, b))).toBe(false);
      got.add(key(a, b));
      const dx = pos[a * 3] - pos[b * 3], dy = pos[a * 3 + 1] - pos[b * 3 + 1], dz = pos[a * 3 + 2] - pos[b * 3 + 2];
      expect(dx * dx + dy * dy + dz * dz).toBeLessThan(h * h);
    }
    let expected = 0;
    const nb = new Map<number, number>();
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const dx = pos[i * 3] - pos[j * 3], dy = pos[i * 3 + 1] - pos[j * 3 + 1], dz = pos[i * 3 + 2] - pos[j * 3 + 2];
      if (dx * dx + dy * dy + dz * dz < h * h) {
        expected++;
        expect(got.has(key(i, j))).toBe(true);
        nb.set(i, (nb.get(i) ?? 0) + 1);
        nb.set(j, (nb.get(j) ?? 0) + 1);
      }
    }
    expect(pairs).toBe(expected);
    expect(got.size).toBe(expected);
    // 邻居数（按槽位 → 粒子号）与暴力一致；对称
    for (let s = 0; s < n; s++) {
      expect(grid.neighborCount[s]).toBe(nb.get(grid.sorted[s]) ?? 0);
    }
    expect(HALF_NEIGHBOR_OFFSETS.length).toBe(42);
    expect(grid.pairCount).toBe(pairs);
    expect(() => grid.build(pos, n + 1)).toThrow(/count 须为/);
    expect(() => new UniformNeighborGrid(dims, 0, n)).toThrow(/h 须为/);
    expect(() => new UniformNeighborGrid(dims, h, 0)).toThrow(/maxParticles/);
  });

  it('UniformNeighborGrid 对表溢出：pairsPerParticle 很小时自动翻倍重建，对表仍完整', () => {
    const n = 64;
    const pos = new Float64Array(n * 3);
    // 全部挤在两个小簇里 → 邻居对数远超 64×1
    for (let i = 0; i < n; i++) {
      pos[i * 3] = (i % 2) * 0.1 + (i % 7) * 1e-3;
      pos[i * 3 + 1] = (i % 3) * 1e-3;
      pos[i * 3 + 2] = (i % 5) * 1e-3;
    }
    const h = 0.5;
    const grid = new UniformNeighborGrid(gridDims([1, 1, 1], h), h, n, 1);
    expect(grid.capacity).toBe(n);
    const pairs = grid.build(pos, n);
    expect(grid.capacity).toBeGreaterThan(n);
    expect(pairs).toBe((n * (n - 1)) / 2);
    expect(grid.pairI.length).toBe(grid.capacity);
  });
});

// ── 3. 求解器 ──────────────────────────────────────────────────────────────

describe('SphFluid：场景 / 参数', () => {
  it('三个场景粒子数恒等于 count、零初速；h = Δ/0.55、质量 = ρ0/S、网格尺寸合理', () => {
    for (const count of [2000, 4000, 8000]) {
      for (const scenario of ['damBreak', 'doubleDam', 'rest'] as const) {
        const f = new SphFluid({ count });
        f.reset(scenario);
        expect(f.count).toBe(count);
        expect(f.scenario).toBe(scenario);
        expect(f.positions.length).toBe(count * 3);
        expect(f.velocities64.every((v) => v === 0)).toBe(true);
        expect(f.time).toBe(0);
        expect(f.steps).toBe(0);
        expect(f.h / f.restSpacing).toBeCloseTo(1 / 0.55, 12);
        expect(f.particleMass * poly6LatticeSum(f.h, f.restSpacing)).toBeCloseTo(f.rho0, 9);
        expect(f.boxSize).toEqual([24, 12, 10]);
        expect(f.dt).toBeCloseTo(1 / 60, 12);
        expect(f.iterations).toBe(3);
        expect(f.viscosity).toBeCloseTo(0.1, 12);
        expect(f.gravity).toEqual([0, 0, -9.81]);
        expect(f.velocityClamp).toBeCloseTo(0.5 * f.h * 60, 9);
        const dims = f.grid!.dims;
        expect(dims.gx).toBeGreaterThanOrEqual(24 / f.h);
        expect(dims.gx).toBeLessThan(24 / f.h + 1);
        // t = 0 的密度快照已就绪
        expect(f.densities.length).toBe(count);
        expect(f.stats().neighborPairs).toBeGreaterThan(0);
      }
    }
    const f = new SphFluid();
    expect(f.count).toBe(4000);
  });

  it('damBreak 初始水柱包围盒 ≈ 8×12×7 m（一个间距以内）；doubleDam 两簇分居两端；rest 铺满箱底', () => {
    const bbox = (f: SphFluid): number[] => {
      const p = f.positions64;
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < f.count; i++) for (let a = 0; a < 3; a++) {
        lo[a] = Math.min(lo[a], p[i * 3 + a]);
        hi[a] = Math.max(hi[a], p[i * 3 + a]);
      }
      return [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], lo[0], hi[0]];
    };
    const dam = new SphFluid({ count: 4000 });
    dam.reset('damBreak');
    const b = bbox(dam);
    // 首末格点中心距 = (n − 1)Δ，n = floor(w/Δ) → 包围盒 ≥ w − 2.5Δ，且 ≤ 设计尺寸
    expect(b[0]).toBeGreaterThan(8 - 2.5 * dam.restSpacing);
    expect(b[0]).toBeLessThanOrEqual(8);
    expect(b[1]).toBeGreaterThan(12 - 2.5 * dam.restSpacing);
    expect(b[1]).toBeLessThanOrEqual(12);
    expect(b[2]).toBeGreaterThan(7 - 2.5 * dam.restSpacing);
    expect(b[2]).toBeLessThanOrEqual(7);
    const dd = new SphFluid({ count: 4000 });
    dd.reset('doubleDam');
    const p = dd.positions64;
    let low = 0, high = 0;
    for (let i = 0; i < dd.count; i++) {
      if (p[i * 3] <= 4) low++;
      else if (p[i * 3] >= 20) high++;
      else throw new Error(`doubleDam 粒子 ${i} 落在中间 x=${p[i * 3]}`);
    }
    expect(low).toBe(2000);
    expect(high).toBe(2000);
    const rest = new SphFluid({ count: 4000 });
    rest.reset('rest');
    const r = bbox(rest);
    expect(r[0]).toBeGreaterThan(24 - 2.5 * rest.restSpacing);
    expect(r[1]).toBeGreaterThan(12 - 2.5 * rest.restSpacing);
    expect(r[3]).toBeGreaterThan(0);
  });

  it('核归一化：rest 场景 t=0 内部粒子的密度比 ρ/ρ0 = 1 ± 2%（理想格子 Σw̃ ≡ 1）', () => {
    const f = new SphFluid({ count: 4000 });
    f.reset('rest');
    const p = f.positions64;
    const h = f.h;
    const box = f.boxSize;
    const ratios: number[] = [];
    for (let i = 0; i < f.count; i++) {
      const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
      if (x > h && x < box[0] - h && y > h && y < box[1] - h && z > h && z < 7 - h) ratios.push(f.densities[i] / f.rho0);
    }
    expect(ratios.length).toBeGreaterThan(1000);
    for (const r of ratios) expect(Math.abs(r - 1)).toBeLessThan(0.02);
  });
});

describe('SphFluid：确定性与数值稳定', () => {
  it('确定性：两个实例同参推进逐位相同；stepSeconds(0.5) 与 30 次 step 逐位相同；reset 回到同一初态', () => {
    const a = new SphFluid({ count: 2000 });
    const b = new SphFluid({ count: 2000 });
    a.stepSeconds(0.5);
    b.stepSeconds(0.5);
    expect(sameBytes(a.positions64, b.positions64)).toBe(true);
    expect(sameBytes(a.velocities64, b.velocities64)).toBe(true);
    expect(sameBytes(a.densities, b.densities)).toBe(true);
    const c = new SphFluid({ count: 2000 });
    for (let i = 0; i < 30; i++) c.step();
    expect(sameBytes(a.positions64, c.positions64)).toBe(true);
    expect(c.steps).toBe(30);
    expect(c.time).toBeCloseTo(0.5, 12);
    const p0 = Float64Array.from(a.positions64);
    a.reset('damBreak');
    expect(a.steps).toBe(0);
    expect(a.time).toBe(0);
    a.stepSeconds(0.5);
    expect(sameBytes(a.positions64, p0)).toBe(true);
    expect(sameBytes(a.positions64, c.positions64)).toBe(true);
  });

  it('500 步无 NaN：位置 / 速度 / 密度 / stats 全有限', () => {
    const f = new SphFluid({ count: 2000 });
    for (let k = 0; k < 500; k++) f.step();
    expect(f.positions64.every(Number.isFinite)).toBe(true);
    expect(f.velocities64.every(Number.isFinite)).toBe(true);
    expect(f.densities.every(Number.isFinite)).toBe(true);
    const s = f.stats();
    for (const v of [s.maxSpeed, s.meanSpeed, s.kineticE, s.meanRho, s.minRho, s.maxRho, s.com[0], s.com[1], s.com[2]]) {
      expect(Number.isFinite(v)).toBe(true);
    }
    expect(s.count).toBe(2000);
    expect(s.steps).toBe(500);
    expect(s.time).toBeCloseTo(500 / 60, 9);
  });

  it('粒子全在箱内（300 步，±1e-3）；障碍盒内无粒子（障碍挡在水路上 + 障碍初始泡在水里两种）', () => {
    const f = new SphFluid({ count: 2000 });
    for (let k = 0; k < 300; k++) f.step();
    expect(f.maxBoundaryViolation()).toBeLessThanOrEqual(1e-3);
    const g = new SphFluid({ count: 2000, obstacles: [{ min: [10, 0, 0], max: [12, 12, 3] }, { min: [2, 4, 1], max: [3, 8, 4] }] });
    let worst = 0;
    for (let k = 0; k < 150; k++) {
      g.step();
      worst = Math.max(worst, g.maxBoundaryViolation());
    }
    expect(worst).toBeLessThanOrEqual(1e-6);
    // 第二个障碍初始就与水柱重叠：第一步后即被推出
    expect(g.maxBoundaryViolation()).toBeLessThanOrEqual(1e-6);
  });

  it('速度限幅 velocityClamp：任意时刻 maxSpeed ≤ 限幅（XSPH 是凸组合不越界）', () => {
    const f = new SphFluid({ count: 2000, velocityClamp: 2 });
    expect(f.velocityClamp).toBe(2);
    for (let k = 0; k < 120; k++) {
      const s = f.step();
      expect(s.maxSpeed).toBeLessThanOrEqual(2 + 1e-9);
    }
  });
});

describe('SphFluid：物理行为', () => {
  it('静水 rest：沉降 3 s 后平均密度 = ρ0 ± 10%，内部中位数 ρ0 ± 5%，且持续变安静', () => {
    const f = new SphFluid({ count: 4000 });
    f.reset('rest');
    const s3 = f.stepSeconds(3);
    expect(Math.abs(s3.meanRho / f.rho0 - 1)).toBeLessThan(0.1);
    // 内部（离所有边界 > h）粒子
    const p = f.positions64;
    const h = f.h;
    const inner: number[] = [];
    for (let i = 0; i < f.count; i++) {
      if (p[i * 3] > h && p[i * 3] < 24 - h && p[i * 3 + 1] > h && p[i * 3 + 1] < 12 - h && p[i * 3 + 2] > h && p[i * 3 + 2] < 4) {
        inner.push(f.densities[i] / f.rho0);
      }
    }
    inner.sort((a, b) => a - b);
    expect(Math.abs(inner[inner.length >> 1] - 1)).toBeLessThan(0.05);
    const s5 = f.stepSeconds(2);
    expect(s5.meanSpeed).toBeLessThan(s3.meanSpeed);
    expect(s5.kineticE).toBeLessThan(s3.kineticE);
    expect(s5.maxSpeed).toBeLessThan(1.5);
  });

  it('单侧约束（缺省）静水安静；allowAttraction 双侧约束下自由面沸腾（文档化缺省的理由）', () => {
    const calm = new SphFluid({ count: 2000 });
    calm.reset('rest');
    const a = calm.stepSeconds(1.5);
    expect(a.meanSpeed).toBeLessThan(0.8);
    const boil = new SphFluid({ count: 2000, allowAttraction: true });
    boil.reset('rest');
    const b = boil.stepSeconds(1.5);
    expect(b.meanSpeed).toBeGreaterThan(2);
    expect(b.meanSpeed).toBeGreaterThan(3 * a.meanSpeed);
  });

  it('溃坝 2 s 后质心 x 向低侧移动 > 2 m、质心高度下降 > 1 m，前锋越过箱中线', () => {
    const f = new SphFluid({ count: 2000 });
    const s0 = f.stats();
    const s = f.stepSeconds(2);
    expect(s.com[0] - s0.com[0]).toBeGreaterThan(2);
    expect(s0.com[2] - s.com[2]).toBeGreaterThan(1);
    const p = f.positions64;
    let xmax = -Infinity;
    for (let i = 0; i < f.count; i++) xmax = Math.max(xmax, p[i * 3]);
    expect(xmax).toBeGreaterThan(12);
    expect(s.maxSpeed).toBeGreaterThan(2);
    // y 方向对称：质心 y 基本不动
    expect(Math.abs(s.com[1] - s0.com[1])).toBeLessThan(0.5);
  });

  it('动能耗散：溃坝动能先升后降，峰值 1.5 s 后 < 60%，5 s 时 < 10%', () => {
    const f = new SphFluid({ count: 2000 });
    const samples: number[] = [];
    for (let k = 0; k < 300; k++) samples.push(f.step().kineticE);
    let peak = 0;
    let peakIdx = 0;
    samples.forEach((v, i) => { if (v > peak) { peak = v; peakIdx = i; } });
    expect(peak).toBeGreaterThan(0);
    expect(peakIdx / 60).toBeGreaterThan(0.5);
    expect(peakIdx / 60).toBeLessThan(2.5);
    const after = Math.min(samples.length - 1, peakIdx + 90);
    expect(samples[after]).toBeLessThan(0.6 * peak);
    expect(samples[299]).toBeLessThan(0.1 * peak);
    // 峰值动能不超过初始可释放势能的 1.8 倍（位置修正是非保守的，允许一定伪能量）：
    // 初始势能 ≈ m g Σ(z − z_final)，z_final = 672/288 = 2.333 m（最终均匀水位）。
    // 2026-12-06 起缺省开启镜像边界粒子：壁面从「欠密度 → λ = 0 → 只靠钳回吸能」变成有压力回推的弹性壁，
    // 前锋撞到 x = 24 端壁时不再被钳回吃掉动能（峰值恰在撞墙时刻），实测 2000 粒子峰值 1.72×PE（关镜像 1.47×PE，
    // 关镜像的 1.5 倍上限见「镜像边界粒子」组的对照用例）。
    const g = new SphFluid({ count: 2000 });
    const m = g.particleMass;
    let pe = 0;
    for (let i = 0; i < g.count; i++) pe += m * 9.81 * (g.positions64[i * 3 + 2] - 672 / 288);
    expect(peak).toBeLessThan(1.8 * pe);
    expect(peak).toBeGreaterThan(0.3 * pe);
  });

  it('doubleDam：两侧水柱向中间汇合（2 s 后中段 x∈[10,14] 有大量粒子，质心 x 不变）', () => {
    const f = new SphFluid({ count: 2000 });
    f.reset('doubleDam');
    const s0 = f.stats();
    const s = f.stepSeconds(2);
    expect(Math.abs(s.com[0] - s0.com[0])).toBeLessThan(0.5);
    let mid = 0;
    for (let i = 0; i < f.count; i++) {
      const x = f.positions64[i * 3];
      if (x > 10 && x < 14) mid++;
    }
    expect(mid).toBeGreaterThan(200);
  });

  it('step(dt) 覆盖步长、stepSeconds(0) 不动、参数 setter 热改生效且非法值不改状态', () => {
    const f = new SphFluid({ count: 500 });
    f.step(1 / 120);
    expect(f.time).toBeCloseTo(1 / 120, 12);
    expect(f.steps).toBe(1);
    const t = f.time;
    const s = f.stepSeconds(0);
    expect(f.time).toBe(t);
    expect(s.steps).toBe(1);
    f.iterations = 4;
    f.viscosity = 0.3;
    f.setGravity([0, 0, -1]);
    expect(f.iterations).toBe(4);
    expect(f.viscosity).toBeCloseTo(0.3, 12);
    expect(f.gravity).toEqual([0, 0, -1]);
    expect(() => { f.iterations = 0; }).toThrow(/iterations 须为/);
    expect(() => { f.viscosity = 1.5; }).toThrow(/viscosity 须在/);
    expect(() => f.setGravity([0, Number.NaN, 0])).toThrow(/setGravity/);
    expect(f.iterations).toBe(4);
    expect(f.viscosity).toBeCloseTo(0.3, 12);
    expect(f.gravity).toEqual([0, 0, -1]);
    // 零重力 + 静止格子 = 完全不动（λ ≡ 0、粘度无差分）
    const z = new SphFluid({ count: 500, gravity: [0, 0, 0] });
    z.reset('rest');
    const zs = z.stepSeconds(1);
    expect(zs.kineticE).toBeLessThan(1e-12);
    expect(zs.maxSpeed).toBeLessThan(1e-9);
  });

  it('stats 与 positions/velocities 视图一致：kineticE = ½mΣ|v|²、com = 位置均值、f32 镜像对应', () => {
    const f = new SphFluid({ count: 1000 });
    f.stepSeconds(0.3);
    const s = f.stats();
    const v = f.velocities64;
    const p = f.positions64;
    let ke = 0;
    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < f.count; i++) {
      ke += 0.5 * f.particleMass * (v[i * 3] ** 2 + v[i * 3 + 1] ** 2 + v[i * 3 + 2] ** 2);
      cx += p[i * 3]; cy += p[i * 3 + 1]; cz += p[i * 3 + 2];
    }
    expect(s.kineticE / ke).toBeCloseTo(1, 12);
    expect(s.com[0]).toBeCloseTo(cx / f.count, 12);
    expect(s.com[1]).toBeCloseTo(cy / f.count, 12);
    expect(s.com[2]).toBeCloseTo(cz / f.count, 12);
    expect(f.positions).toBeInstanceOf(Float32Array);
    expect(f.positions.length).toBe(3000);
    for (let i = 0; i < 3000; i++) {
      expect(f.positions[i]).toBe(Math.fround(p[i]));
      expect(f.velocities[i]).toBe(Math.fround(v[i]));
    }
    expect(s.stepMs).toBeGreaterThanOrEqual(0);
    expect(f.stepMs).toBe(s.stepMs);
  });
});

describe('SphFluid：入参校验（非法值抛错）', () => {
  it('构造选项逐项校验', () => {
    expect(() => new SphFluid({ count: 0 })).toThrow(/count 须为/);
    expect(() => new SphFluid({ count: -1 })).toThrow(/count 须为/);
    expect(() => new SphFluid({ count: 2.5 })).toThrow(/count 须为/);
    expect(() => new SphFluid({ boxSize: [0, 12, 10] })).toThrow(/boxSize/);
    expect(() => new SphFluid({ boxSize: [24, -1, 10] })).toThrow(/boxSize/);
    expect(() => new SphFluid({ boxSize: [24, Number.NaN, 10] })).toThrow(/boxSize/);
    expect(() => new SphFluid({ boxSize: [24, 12] as unknown as Vec3 })).toThrow(/boxSize/);
    expect(() => new SphFluid({ h: 0 })).toThrow(/h 须为/);
    expect(() => new SphFluid({ h: Number.NaN })).toThrow(/h 须为/);
    expect(() => new SphFluid({ restRatio: 0 })).toThrow(/restRatio/);
    expect(() => new SphFluid({ restRatio: 1 })).toThrow(/restRatio/);
    expect(() => new SphFluid({ rho0: 0 })).toThrow(/rho0/);
    expect(() => new SphFluid({ dt: 0 })).toThrow(/dt 须为/);
    expect(() => new SphFluid({ dt: Number.POSITIVE_INFINITY })).toThrow(/dt 须为/);
    expect(() => new SphFluid({ iterations: 0 })).toThrow(/iterations/);
    expect(() => new SphFluid({ iterations: 17 })).toThrow(/iterations/);
    expect(() => new SphFluid({ iterations: 2.5 })).toThrow(/iterations/);
    expect(() => new SphFluid({ viscosity: -0.1 })).toThrow(/viscosity/);
    expect(() => new SphFluid({ viscosity: 1.1 })).toThrow(/viscosity/);
    expect(() => new SphFluid({ gravity: [0, Number.NaN, -9.81] })).toThrow(/gravity/);
    expect(() => new SphFluid({ gravity: [0, -9.81] as unknown as Vec3 })).toThrow(/gravity/);
    expect(() => new SphFluid({ obstacles: [{ min: [5, 5, 5], max: [5, 5, 5] }] })).toThrow(/min < max/);
    expect(() => new SphFluid({ obstacles: [{ min: [5, 5, 5], max: [4, 6, 6] }] })).toThrow(/min < max/);
    expect(() => new SphFluid({ obstacles: [{ min: [5, 5, Number.NaN], max: [6, 6, 6] }] })).toThrow(/obstacles/);
    expect(() => new SphFluid({ velocityClamp: 0 })).toThrow(/velocityClamp/);
    expect(() => new SphFluid({ epsilon: 0 })).toThrow(/epsilon/);
    expect(() => new SphFluid({ artificialPressure: -1 })).toThrow(/artificialPressure/);
    expect(() => new SphFluid({ maxCorrectionH: 0 })).toThrow(/maxCorrectionH/);
    expect(() => new SphFluid({ allowAttraction: 1 as unknown as boolean })).toThrow(/allowAttraction/);
    // 合法边界值
    expect(() => new SphFluid({ count: 1, iterations: 1, viscosity: 0, artificialPressure: 0, restRatio: 0.99 })).not.toThrow();
  });

  it('step / stepSeconds / reset 的非法入参抛错且不推进', () => {
    const f = new SphFluid({ count: 100 });
    expect(() => f.step(0)).toThrow(/dt 须为/);
    expect(() => f.step(-1)).toThrow(/dt 须为/);
    expect(() => f.step(Number.NaN)).toThrow(/dt 须为/);
    expect(() => f.stepSeconds(-1)).toThrow(/seconds 须为/);
    expect(() => f.stepSeconds(Number.NaN)).toThrow(/seconds 须为/);
    expect(() => f.reset('bogus' as 'damBreak')).toThrow(/未知场景/);
    expect(f.steps).toBe(0);
    expect(f.time).toBe(0);
  });
});

describe('SphFluid：性能', () => {
  it('8000 粒子溃坝：预热后步耗时中位数 < 40 ms（宽松上限防 CI 抖动；本机实测见交接文档）', () => {
    const f = new SphFluid({ count: 8000 });
    const times: number[] = [];
    for (let k = 0; k < 30; k++) {
      const s = f.step();
      if (k >= 10) times.push(s.stepMs);
    }
    times.sort((a, b) => a - b);
    const median = times[times.length >> 1];
    console.info(`[sphFluid] 8000 粒子步耗时 median=${median.toFixed(2)} ms min=${times[0].toFixed(2)} max=${times[times.length - 1].toFixed(2)}（缺省开镜像，镜像数 ${f.boundaryMirrorCount}，对数 ${f.neighborPairCount}）`);
    expect(median).toBeLessThan(40);
    expect(times[0]).toBeGreaterThan(0);
  });
});

// ── 3b. 镜像边界粒子 ────────────────────────────────────────────────────────

/** 近壁判定：到五个箱壁（x = 0 / sx、y = 0 / sy、z = 0；顶面开口）的最小距离 < h。 */
function wallDistance(f: SphFluid, i: number): number {
  const p = f.positions64;
  const [sx, sy] = f.boxSize;
  const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
  return Math.min(x, sx - x, y, sy - y, z);
}

describe('SphFluid：镜像边界粒子（近壁密度亏缺修复）', () => {
  it('开关与计数：缺省开；boundaryMirrors: false → 镜像 0、条目 = count；entryCount = count + 镜像数；stats 同步；非法选项抛错', () => {
    const on = new SphFluid({ count: 2000 });
    on.reset('rest');
    expect(on.boundaryMirrors).toBe(true);
    expect(on.boundaryMirrorCount).toBeGreaterThan(0);
    expect(on.entryCount).toBe(on.count + on.boundaryMirrorCount);
    expect(on.stats().boundaryMirrors).toBe(on.boundaryMirrorCount);
    expect(on.positions.length).toBe(on.count * 3);
    expect(on.densities.length).toBe(on.count);
    on.stepSeconds(0.5);
    expect(on.entryCount).toBe(on.count + on.boundaryMirrorCount);
    expect(on.stats().boundaryMirrors).toBe(on.boundaryMirrorCount);
    const off = new SphFluid({ count: 2000, boundaryMirrors: false });
    expect(off.boundaryMirrors).toBe(false);
    off.reset('rest');
    expect(off.boundaryMirrorCount).toBe(0);
    expect(off.entryCount).toBe(off.count);
    off.stepSeconds(0.5);
    expect(off.boundaryMirrorCount).toBe(0);
    expect(off.stats().boundaryMirrors).toBe(0);
    expect(() => new SphFluid({ boundaryMirrors: 1 as unknown as boolean })).toThrow(/boundaryMirrors/);
  });

  it('t = 0 镜像位置 = 源粒子关于近壁的反射：每个镜像都能反推到唯一的 < h 近壁源粒子；源粒子恰好生成 2^k − 1 个（棱 3 / 角 7）', () => {
    const f = new SphFluid({ count: 4000 });
    f.reset('rest');
    const p = f.positions64;
    const n = f.count;
    const h = f.h;
    const [sx, sy] = f.boxSize;
    const key = (x: number, y: number, z: number): string => `${x.toFixed(9)},${y.toFixed(9)},${z.toFixed(9)}`;
    const byPos = new Map<string, number>();
    const nearWalls = new Map<number, number>();   // 源粒子 → 近壁轴数
    for (let i = 0; i < n; i++) {
      const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
      byPos.set(key(x, y, z), i);
      let k = 0;
      if (x < h || x > sx - h) k++;
      if (y < h || y > sy - h) k++;
      if (z < h) k++;
      if (k > 0) nearWalls.set(i, k);
    }
    expect(nearWalls.size).toBeGreaterThan(n * 0.2);
    const g = f.grid!;
    const perSource = new Map<number, number>();
    let mirrors = 0;
    const edgeSrc = new Set<number>();
    const cornerSrc = new Set<number>();
    for (let s = 0; s < f.entryCount; s++) {
      const e = g.sorted[s];
      if (e < n) continue;
      mirrors++;
      expect(g.slotReal[s]).toBe(0);
      const mx = g.sortedPos[s * 3], my = g.sortedPos[s * 3 + 1], mz = g.sortedPos[s * 3 + 2];
      // 反推：箱外的轴取反射
      const rx = mx < 0 || mx > sx, ry = my < 0 || my > sy, rz = mz < 0;
      expect(rx || ry || rz).toBe(true);
      expect(mz).toBeLessThanOrEqual(0.7 * f.boxSize[2]);   // 顶面开口：镜像只在侧壁 / 底面之外
      const x = rx ? (mx < 0 ? -mx : 2 * sx - mx) : mx;
      const y = ry ? (my < 0 ? -my : 2 * sy - my) : my;
      const z = rz ? -mz : mz;
      const src = byPos.get(key(x, y, z));
      expect(src).toBeDefined();
      // 镜像反射的轴数 k ≤ 源粒子近壁轴数（近 k_s 面墙的源粒子生成全部 2^k_s − 1 种非空反射组合）
      const k = (rx ? 1 : 0) + (ry ? 1 : 0) + (rz ? 1 : 0);
      const ks = nearWalls.get(src)!;
      expect(ks).toBeGreaterThanOrEqual(k);
      expect(k).toBeGreaterThanOrEqual(1);
      if (ks === 2) edgeSrc.add(src!);
      if (ks === 3) cornerSrc.add(src!);
      // 源粒子到每个被反射墙面的距离 < h
      if (rx) expect(Math.min(p[src! * 3], sx - p[src! * 3])).toBeLessThan(h);
      if (ry) expect(Math.min(p[src! * 3 + 1], sy - p[src! * 3 + 1])).toBeLessThan(h);
      if (rz) expect(p[src! * 3 + 2]).toBeLessThan(h);
      perSource.set(src!, (perSource.get(src!) ?? 0) + 1);
    }
    expect(mirrors).toBe(f.boundaryMirrorCount);
    expect(edgeSrc.size).toBeGreaterThan(0);     // 棱：3 个镜像
    expect(cornerSrc.size).toBeGreaterThan(0);   // 角：7 个镜像
    // 每个近壁源粒子恰好 2^k − 1 个镜像，且没有非近壁粒子生成镜像
    expect(perSource.size).toBe(nearWalls.size);
    for (const [src, cnt] of perSource) expect(cnt).toBe(2 ** nearWalls.get(src)! - 1);
    // 对表里没有「镜像 × 镜像」的对；镜像槽位只与真实粒子配对
    let rm = 0;
    for (let k = 0; k < g.pairCount; k++) {
      const a = g.sorted[g.pairI[k]] >= n, b = g.sorted[g.pairJ[k]] >= n;
      expect(a && b).toBe(false);
      if (a || b) rm++;
    }
    expect(rm).toBeGreaterThan(0);
  });

  it('静水 rest 3 s：全箱平均密度 ρ0 ± 3%，靠墙 (< h) 粒子平均密度 ≥ 0.97 ρ0（含 / 不含自由面带），平均速率 ≤ 0.3 m/s，无 NaN、全在箱内', () => {
    const f = new SphFluid({ count: 4000 });
    f.reset('rest');
    const s3 = f.stepSeconds(3);
    const rho0 = f.rho0;
    expect(Math.abs(s3.meanRho / rho0 - 1)).toBeLessThan(0.03);
    const h = f.h;
    const p = f.positions64;
    const zMax = Math.max(...Array.from({ length: f.count }, (_, i) => p[i * 3 + 2]));
    const nearAll: number[] = [];
    const nearBulk: number[] = [];
    const off = new SphFluid({ count: 4000, boundaryMirrors: false });
    off.reset('rest');
    const firstLayerOn: number[] = [];
    const firstLayerOff: number[] = [];
    const po = off.positions64;
    for (let i = 0; i < f.count; i++) {
      const dw = wallDistance(f, i);
      if (dw < h) {
        nearAll.push(f.densities[i] / rho0);
        if (p[i * 3 + 2] < zMax - 2 * h) nearBulk.push(f.densities[i] / rho0);
      }
      // t = 0 对照：第一层（到壁 < Δ）的平均密度，镜像应明显更高
      if (Math.min(p[i * 3], f.boxSize[0] - p[i * 3], p[i * 3 + 1], f.boxSize[1] - p[i * 3 + 1], p[i * 3 + 2]) < 0.75 * f.restSpacing) firstLayerOn.push(f.densities[i] / rho0);
      if (Math.min(po[i * 3], off.boxSize[0] - po[i * 3], po[i * 3 + 1], off.boxSize[1] - po[i * 3 + 1], po[i * 3 + 2]) < 0.75 * off.restSpacing) firstLayerOff.push(off.densities[i] / rho0);
    }
    const mean = (a: number[]): number => a.reduce((s, v) => s + v, 0) / a.length;
    expect(nearAll.length).toBeGreaterThan(400);
    expect(nearBulk.length).toBeGreaterThan(200);
    expect(mean(nearAll)).toBeGreaterThanOrEqual(0.97);
    expect(mean(nearBulk)).toBeGreaterThanOrEqual(0.97);
    // t = 0 第一层：有镜像 ≥ 0.95，且比无镜像高 ≥ 0.08（K 包记录无镜像时 0.8–0.95）
    expect(mean(firstLayerOn)).toBeGreaterThanOrEqual(0.95);
    expect(mean(firstLayerOn) - mean(firstLayerOff)).toBeGreaterThanOrEqual(0.08);
    expect(s3.meanSpeed).toBeLessThanOrEqual(0.3);
    expect(f.positions64.every(Number.isFinite)).toBe(true);
    expect(f.velocities64.every(Number.isFinite)).toBe(true);
    expect(f.densities.every(Number.isFinite)).toBe(true);
    expect(f.maxBoundaryViolation()).toBeLessThanOrEqual(1e-3);
    // 持续变安静
    const s5 = f.stepSeconds(2);
    expect(s5.meanSpeed).toBeLessThan(s3.meanSpeed);
  });

  it('镜像速度法向取反 → XSPH 耗散近壁法向速度、切向不变（自由滑移）：零初速 + 重力一步，底层 |vz| 有镜像 < 无镜像；只近底面的粒子 vx 不变', () => {
    const run = (boundaryMirrors: boolean): { bottomVz: number; floorVx: number; topVz: number } => {
      const f = new SphFluid({ count: 2000, gravity: [-2, 0, -9.81], viscosity: 0.5, boundaryMirrors });
      f.reset('rest');
      f.step();
      const h = f.h;
      const [sx, sy] = f.boxSize;
      const p = f.positions64;
      const v = f.velocities64;
      let bz = 0, bn = 0, fx = 0, fn = 0, tz = 0, tn = 0, zMax = 0;
      for (let i = 0; i < f.count; i++) zMax = Math.max(zMax, p[i * 3 + 2]);
      for (let i = 0; i < f.count; i++) {
        const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
        if (z < h) {
          bz += Math.abs(v[i * 3 + 2]);
          bn++;
          // 只近底面、不近侧壁：vx 对底面镜像是切向分量
          if (x >= h && x <= sx - h && y >= h && y <= sy - h) { fx += v[i * 3]; fn++; }
        } else if (z > zMax - h && wallDistance(f, i) >= h) { tz += Math.abs(v[i * 3 + 2]); tn++; }
      }
      return { bottomVz: bz / bn, floorVx: fx / fn, topVz: tz / tn };
    };
    const off = run(false);
    const on = run(true);
    expect(off.bottomVz).toBeGreaterThan(0.02);           // 重力一步后（钳回 + 压力修正后）底层仍向下
    expect(on.bottomVz).toBeLessThan(0.8 * off.bottomVz); // 自己的镜像给出 (0, −2v_n) 的粘度项
    // 远离壁面的顶层粒子不直接与镜像配对，只通过压力场间接受影响（< 15%）
    expect(Math.abs(on.topVz - off.topVz)).toBeLessThan(0.15 * off.topVz);
    // 底面镜像只反射 z 分量：只近底面的粒子 vx（切向）与无镜像一致（实测差 16%，来自压力场的间接耦合；
    // 直接的粘度项只作用于法向 —— 对照：|vz| 被耗散到无镜像的 48%）
    expect(Math.abs(off.floorVx)).toBeGreaterThan(0.005);
    expect(Math.abs(on.floorVx - off.floorVx)).toBeLessThan(0.25 * Math.abs(off.floorVx));
  });

  it('确定性（开镜像）：两个实例 stepSeconds(0.5) 逐位相同；stepSeconds 与逐步逐位相同；reset 回到同一初态', () => {
    const a = new SphFluid({ count: 2000 });
    const b = new SphFluid({ count: 2000 });
    a.reset('doubleDam');
    b.reset('doubleDam');
    a.stepSeconds(0.5);
    b.stepSeconds(0.5);
    expect(a.boundaryMirrorCount).toBe(b.boundaryMirrorCount);
    expect(sameBytes(a.positions64, b.positions64)).toBe(true);
    expect(sameBytes(a.velocities64, b.velocities64)).toBe(true);
    expect(sameBytes(a.densities, b.densities)).toBe(true);
    const c = new SphFluid({ count: 2000 });
    c.reset('doubleDam');
    for (let i = 0; i < 30; i++) c.step();
    expect(sameBytes(a.positions64, c.positions64)).toBe(true);
    const snap = Float64Array.from(a.positions64);
    a.reset('doubleDam');
    a.stepSeconds(0.5);
    expect(sameBytes(a.positions64, snap)).toBe(true);
  });

  it('关镜像（boundaryMirrors: false）时轨迹与无镜像实现一致：溃坝峰值动能 ≤ 1.5 × 可释放势能（K 包原口径），开镜像 ≤ 1.8 ×', () => {
    const g = new SphFluid({ count: 2000 });
    const m = g.particleMass;
    let pe = 0;
    for (let i = 0; i < g.count; i++) pe += m * 9.81 * (g.positions64[i * 3 + 2] - 672 / 288);
    const peakOf = (boundaryMirrors: boolean): number => {
      const f = new SphFluid({ count: 2000, boundaryMirrors });
      let peak = 0;
      for (let k = 0; k < 200; k++) peak = Math.max(peak, f.step().kineticE);
      return peak;
    };
    expect(peakOf(false) / pe).toBeLessThan(1.5);
    expect(peakOf(true) / pe).toBeLessThan(1.8);
    expect(peakOf(true)).toBeGreaterThan(peakOf(false));   // 弹性壁不再靠钳回吸能
  });
});

// ── 4. 场景放置 ────────────────────────────────────────────────────────────

describe('sphFrameFromMatrix / sphLocalToEcef', () => {
  it('基向量来自引擎 Transforms.eastNorthUpToFixedFrame：单位长、两两正交、原点逐位保留；局部 (0,0,R) → origin + up', () => {
    const frame = frameAt(114.305, 30.535);
    const m = Transforms.eastNorthUpToFixedFrame(new Cartesian3(1, 2, 3));
    expect(m.values.length).toBe(16);
    const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    for (const v of [frame.east, frame.north, frame.up]) expect(Math.hypot(v[0], v[1], v[2])).toBeCloseTo(1, 6);
    // 基向量来自 f32 矩阵：正交性到 1e-6
    expect(Math.abs(dot(frame.east, frame.north))).toBeLessThan(1e-6);
    expect(Math.abs(dot(frame.east, frame.up))).toBeLessThan(1e-6);
    expect(Math.abs(dot(frame.north, frame.up))).toBeLessThan(1e-6);
    // 椭球面归一化 ECEF（WGS84，h = 0）：(lon 114.305°, lat 30.535°) ≈ (−0.355, 0.787, 0.505)
    expect(frame.origin[0]).toBeCloseTo(-0.355, 2);
    expect(frame.origin[1]).toBeCloseTo(0.787, 2);
    expect(frame.origin[2]).toBeCloseTo(0.505, 2);
    expect(Math.hypot(frame.origin[0], frame.origin[1], frame.origin[2])).toBeLessThan(1.01);
    // 东 = (−sinλ, cosλ, 0)
    const lam = 114.305 * Math.PI / 180;
    expect(frame.east[0]).toBeCloseTo(-Math.sin(lam), 6);
    expect(frame.east[1]).toBeCloseTo(Math.cos(lam), 6);
    expect(Math.abs(frame.east[2])).toBeLessThan(1e-6);
    expect(frame.up[2]).toBeGreaterThan(0.45);
    const o = sphLocalToEcef(frame, 0, 0, 0);
    expect(o).toEqual([frame.origin[0], frame.origin[1], frame.origin[2]]);
    const up = sphLocalToEcef(frame, 0, 0, SPH_EARTH_RADIUS_M);
    for (let a = 0; a < 3; a++) expect(up[a] - frame.origin[a]).toBeCloseTo(frame.up[a], 9);
    const east = sphLocalToEcef(frame, SPH_EARTH_RADIUS_M, 0, 0);
    for (let a = 0; a < 3; a++) expect(east[a] - frame.origin[a]).toBeCloseTo(frame.east[a], 9);
    // 不传 out 时返回新数组，传 out 时写入 out
    const out: Vec3 = [9, 9, 9];
    expect(sphLocalToEcef(frame, 1, 2, 3, out)).toBe(out);
    expect(out[0]).not.toBe(9);
  });

  it('非法入参抛错', () => {
    const frame = frameAt(0, 0);
    expect(() => sphFrameFromMatrix([0, Number.NaN, 0], Transforms.eastNorthUpToFixedFrame(new Cartesian3(1, 0, 0)))).toThrow(/origin/);
    expect(() => sphFrameFromMatrix([0, 0, 0], { values: [1, 2, 3] })).toThrow(/16 个元素/);
    expect(() => sphFrameFromMatrix([0, 0, 0], null as unknown as { values: ArrayLike<number> })).toThrow(/矩阵/);
    expect(() => sphLocalToEcef(frame, Number.NaN, 0, 0)).toThrow(/有限数/);
  });
});

// ── 5. 渲染 pass：WGSL 守卫 ────────────────────────────────────────────────

describe('SphFluidPass：WGSL 守卫（入口点 IO 属性是 node 自检盲区）', () => {
  it('@vertex / @fragment 入口点齐全；VS 输出带 @builtin(position) + @location(0..3)；VS 输入 @location(0/1/2)；FS 输出 @builtin(frag_depth) + @location(0)', () => {
    const code = blankWgslComments(SPH_FLUID_WGSL);
    expect(code).toContain('@vertex');
    expect(code).toContain('@fragment');
    expect(code).toMatch(/@vertex\s+fn\s+vs_main\s*\(/);
    expect(code).toMatch(/@fragment\s+fn\s+fs_main\s*\(/);
    // VS 输出结构
    const vsOut = /struct\s+SphVsOut\s*\{([^}]*)\}/.exec(code);
    expect(vsOut).not.toBeNull();
    expect(vsOut![1]).toMatch(/@builtin\(position\)\s+pos\s*:\s*vec4<f32>/);
    for (const loc of [0, 1, 2, 3]) expect(vsOut![1]).toMatch(new RegExp(`@location\\(${loc}\\)`));
    // 每个成员都带 IO 属性（没有裸成员）
    for (const line of vsOut![1].split(',').map((s) => s.trim()).filter((s) => s.length > 0)) {
      expect(line).toMatch(/^@(builtin|location)\(/);
    }
    // VS 输入：QuadVertex location 0、SphInstance location 1/2
    const inst = /struct\s+SphInstance\s*\{([^}]*)\}/.exec(code);
    expect(inst![1]).toMatch(/@location\(1\)\s+offset\s*:\s*vec3<f32>/);
    expect(inst![1]).toMatch(/@location\(2\)\s+speed\s*:\s*f32/);
    expect(code).toMatch(/struct\s+QuadVertex\s*\{\s*@location\(0\)\s+corner\s*:\s*vec2<f32>/);
    // FS 输出：frag_depth + location(0)
    const fsOut = /struct\s+SphFsOut\s*\{([^}]*)\}/.exec(code);
    expect(fsOut).not.toBeNull();
    expect(fsOut![1]).toMatch(/@builtin\(frag_depth\)\s+depth\s*:\s*f32/);
    expect(fsOut![1]).toMatch(/@location\(0\)\s+color\s*:\s*vec4<f32>/);
    expect(code).toMatch(/fn\s+fs_main\s*\([^)]*\)\s*->\s*SphFsOut/);
    expect(code).toMatch(/fn\s+vs_main\s*\([^)]*\)\s*->\s*SphVsOut/);
  });

  it('FS 圆外 discard、球面法线还原、Lambert + 高光、相机相对坐标、相机背后剔除', () => {
    const code = blankWgslComments(SPH_FLUID_WGSL);
    expect(code).toMatch(/if\s*\(r2 > 1\.0\)\s*\{\s*discard;\s*\}/);
    expect(code).toContain('sqrt(max(0.0, 1.0 - r2))');
    expect(code).toContain('max(dot(nWorld, l), 0.0)');
    expect(code).toContain('pow(max(dot(nWorld, hv), 1e-4), sph.lightDir.w)');
    expect(code).toContain('sph.relCenter.xyz');
    expect(code).toContain('if (clip.w <= 0.0)');
    expect(code).toContain('@group(0) @binding(0) var<uniform> sph : SphUniforms;');
    expect(code).not.toContain('@binding(1)');
  });

  it('SphUniforms：全部 vec4 / mat4x4，两种 vec2 对齐规则下布局一致、256 B、偏移钉值', () => {
    const defs = collectWgslDefs(blankWgslComments(SPH_FLUID_WGSL));
    const def = structDef(defs, 'SphUniforms');
    const sens = ruleSensitivity(def, defs);
    expect(isRuleSensitive(sens)).toBe(false);
    expect(sens.layouts.current.size).toBe(SPH_PASS_UNIFORM_BYTES);
    expect(SPH_PASS_UNIFORM_BYTES).toBe(256);
    const offsets = sens.layouts.current.offsets as Record<string, number>;
    expect(offsets).toEqual({
      viewProj: 0, relCenter: 64, viewport: 80, params: 96, basisE: 112, basisN: 128, basisU: 144,
      camRight: 160, camUp: 176, lightDir: 192, colorSlow: 208, colorFast: 224, shading: 240,
    });
    for (const member of def.members) {
      expect(['vec4<f32>', 'mat4x4<f32>']).toContain(member.typeText.trim());
    }
    expect(def.members).toHaveLength(13);
  });
});

// ── 6. 渲染 pass：假 device ────────────────────────────────────────────────

describe('SphFluidPass：无 GPU 构造 / 假 device 资源与执行', () => {
  const frame = frameAt(114.305, 30.535);

  it('无 GPU 构造 + prepare + execute + destroy 不抛；destroy 幂等；默认参数正确', () => {
    const fluid = new SphFluid({ count: 100 });
    const p = new SphFluidPass(null, fluid, frame);
    expect(p.label).toBe('SphFluidPass');
    expect(p.show).toBe(true);
    expect(p.fluid).toBe(fluid);
    expect(p.frame.origin).toEqual(frame.origin);
    expect(p.radiusM).toBeCloseTo(0.6 * fluid.restSpacing, 12);
    p.radiusM = 0.25;
    expect(p.radiusM).toBe(0.25);
    p.radiusM = 0;
    expect(p.radiusM).toBeCloseTo(0.6 * fluid.restSpacing, 12);
    expect(() => { p.radiusM = -1; }).toThrow(/radiusM 须为/);
    expect(p.radiusM).toBeCloseTo(0.6 * fluid.restSpacing, 12);
    expect(p.lightDir).toHaveLength(3);
    expect(Math.hypot(...p.lightDir)).toBeCloseTo(1, 12);
    expect(p.depthSize).toEqual([0, 0]);
    expect(() => p.prepare()).not.toThrow();
    expect(() => p.execute({} as GPUCommandEncoder, {} as GPUTextureView, 0)).not.toThrow();
    p.updateCamera(fakeCamera());
    expect(() => p.execute({} as GPUCommandEncoder, {} as GPUTextureView, 0)).not.toThrow();
    expect(() => p.resize(100, 100)).not.toThrow();
    p.setTargetFormat('rgba16float');
    expect(() => p.destroy()).not.toThrow();
    expect(() => p.destroy()).not.toThrow();
    // 非法选项
    expect(() => new SphFluidPass(null, fluid, frame, { radiusM: 0 })).toThrow(/radiusM/);
    expect(() => new SphFluidPass(null, fluid, frame, { color: [2, 0, 0] })).toThrow(/color/);
    expect(() => new SphFluidPass(null, fluid, frame, { fastColor: [0, 0] as unknown as Vec3 })).toThrow(/fastColor/);
    expect(() => new SphFluidPass(null, fluid, frame, { lightDir: [0, 0, 0] })).toThrow(/lightDir/);
    expect(() => new SphFluidPass(null, fluid, frame, { alpha: 2 })).toThrow(/alpha 须在/);
    expect(() => new SphFluidPass(null, fluid, frame, { opacity: -1 })).toThrow(/opacity 须在/);
    expect(() => new SphFluidPass(null, fluid, frame, { speedRef: 0 })).toThrow(/speedRef 须在/);
    expect(() => new SphFluidPass(null, fluid, frame, { shininess: 0 })).toThrow(/shininess 须在/);
    const withNull = new SphFluidPass(null, null, frame);
    expect(() => withNull.execute({} as GPUCommandEncoder, {} as GPUTextureView, 0)).not.toThrow();
    withNull.destroy();
  });

  it('GPU 资源：UBO 256 B、BGL 单 uniform VERTEX|FRAGMENT、alpha 混合、depth24plus 写深度 less、两槽顶点布局、自备深度纹理 = drawingBuffer 尺寸', () => {
    const h = makeHarness();
    const fluid = new SphFluid({ count: 64 });
    const p = new SphFluidPass(h.ctx, fluid, frame, { radiusM: 0.3 });
    p.prepare();
    expect(buf(h, 'SphFluidPass.Uniforms')!.size).toBe(256);
    expect(buf(h, 'SphFluidPass.Uniforms')!.usage! & BUF_UNIFORM).toBeTruthy();
    expect(buf(h, 'SphFluidPass.Instances')!.size).toBe(64 * SPH_INSTANCE_BYTES);
    expect(SPH_INSTANCE_BYTES).toBe(16);
    expect(buf(h, 'SphFluidPass.Quad')!.size).toBe(SPH_QUAD_CORNERS.length * 8);
    expect(writes(h, 'SphFluidPass.Quad')[0].f32.length).toBe(12);
    const bgl = h.bgls.find((b) => b.label === 'SphFluidPass.BGL')!;
    expect(bgl.entries).toHaveLength(1);
    expect(bgl.entries[0]).toMatchObject({ binding: 0, visibility: STAGE_VERTEX | STAGE_FRAGMENT, buffer: { type: 'uniform' } });
    const pipe = h.renderPipelines.find((q) => q.label === 'SphFluidPass.Pipeline')!;
    const target = Array.from((pipe.fragment as GPUFragmentState).targets!)[0]!;
    expect(target.format).toBe('bgra8unorm');
    expect(target.blend).toEqual({
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    });
    expect(pipe.depthStencil).toEqual({ format: SPH_DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' });
    expect(SPH_DEPTH_FORMAT).toBe('depth24plus');
    expect(pipe.primitive?.topology).toBe('triangle-list');
    expect(pipe.primitive?.cullMode).toBe('none');
    const buffers = Array.from((pipe.vertex as GPUVertexState).buffers!);
    expect(buffers[0]!.arrayStride).toBe(8);
    expect(buffers[0]!.attributes).toEqual([{ shaderLocation: 0, offset: 0, format: 'float32x2' }]);
    expect(buffers[1]!.stepMode).toBe('instance');
    expect(buffers[1]!.arrayStride).toBe(16);
    expect(buffers[1]!.attributes).toEqual([
      { shaderLocation: 1, offset: 0, format: 'float32x3' },
      { shaderLocation: 2, offset: 12, format: 'float32' },
    ]);
    expect(h.modules).toContain(SPH_FLUID_WGSL);
    // 深度纹理：首帧未 resize 时取 drawingBuffer 尺寸
    const depth = h.textures.find((t) => t.label === 'SphFluidPass.Depth')!;
    expect(depth).toBeDefined();
    expect(Array.from(depth.desc.size as Iterable<number>)).toEqual([640, 360, 1]);
    expect(depth.desc.format).toBe('depth24plus');
    expect(depth.desc.usage! & TEX_RENDER_ATTACHMENT).toBeTruthy();
    expect(p.depthSize).toEqual([640, 360]);
    p.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
    expect(h.textures.every((t) => t.destroyed)).toBe(true);
  });

  it('execute：无相机不画；有相机 → render pass（颜色 load + 自备深度 clear/1）、draw(6, n)、实例与 UBO 上传内容', () => {
    const h = makeHarness();
    const fluid = new SphFluid({ count: 32 });
    fluid.stepSeconds(0.1);
    const p = new SphFluidPass(h.ctx, fluid, frame, { radiusM: 0.3 });
    const target = { label: 'T' } as unknown as GPUTextureView;
    p.execute(h.encoder, target, 0);
    expect(h.renderPassDescs.length).toBe(0);
    const cam = fakeCamera();
    p.updateCamera(cam);
    p.execute(h.encoder, target, 1.5);
    expect(h.renderPassDescs.length).toBe(1);
    const desc = h.renderPassDescs[0];
    expect(desc.label).toBe('SphFluidPass');
    expect(desc.colorAttachments[0].loadOp).toBe('load');
    expect(desc.colorAttachments[0].view).toBe(target);
    expect(desc.depth).toBeDefined();
    expect(desc.depth!.view!.label).toBe('SphFluidPass.DepthView');
    expect(desc.depth!.depthLoadOp).toBe('clear');
    expect(desc.depth!.depthClearValue).toBe(1);
    expect(desc.depth!.depthStoreOp).toBe('discard');
    expect(h.passes[0].draws).toEqual([6, 32]);
    expect(h.passes[0].vertexBuffers).toHaveLength(2);
    expect(h.passes[0].bindGroups).toHaveLength(1);
    expect(h.passes[0].ended).toBe(true);
    // 实例：偏移 = 位置 / 地球半径（f32），速度归一化
    const inst = lastWrite(h, 'SphFluidPass.Instances');
    expect(inst.f32.length).toBe(32 * 4);
    for (let i = 0; i < 32; i++) {
      expect(inst.f32[i * 4]).toBe(Math.fround(fluid.positions64[i * 3] / SPH_EARTH_RADIUS_M));
      expect(inst.f32[i * 4 + 1]).toBe(Math.fround(fluid.positions64[i * 3 + 1] / SPH_EARTH_RADIUS_M));
      expect(inst.f32[i * 4 + 2]).toBe(Math.fround(fluid.positions64[i * 3 + 2] / SPH_EARTH_RADIUS_M));
      const sp = Math.hypot(fluid.velocities64[i * 3], fluid.velocities64[i * 3 + 1], fluid.velocities64[i * 3 + 2]) / 6;
      expect(inst.f32[i * 4 + 3]).toBe(Math.fround(Math.min(1, sp)));
    }
    // UBO：viewProj'（平移列 = VP·(camPos,1)）、relCenter、viewport、params、基向量、相机 right/up、光照、颜色
    const u = lastWrite(h, 'SphFluidPass.Uniforms').f32;
    expect(u.length).toBe(64);
    const m = cam.viewProjectionMatrix.values;
    const cp = cam.position;
    for (let i = 0; i < 12; i++) expect(u[i]).toBe(m[i]);
    for (let i = 0; i < 4; i++) {
      expect(u[i + 12]).toBeCloseTo(m[i] * cp.x + m[i + 4] * cp.y + m[i + 8] * cp.z + m[i + 12], 6);
    }
    const R = SPH_EARTH_RADIUS_M;
    expect(u[16]).toBe(Math.fround(frame.origin[0] - cp.x));
    expect(u[17]).toBe(Math.fround(frame.origin[1] - cp.y));
    expect(u[18]).toBe(Math.fround(frame.origin[2] - cp.z));
    expect(u[19]).toBe(Math.fround(0.3 / R));
    expect(u[20]).toBe(640);
    expect(u[21]).toBe(360);
    expect(u[22]).toBe(Math.fround(2 / 640));
    expect(u[23]).toBe(Math.fround(2 / 360));
    expect(u[24]).toBeCloseTo(180 / Math.tan(Math.atan(0.5)), 5);   // (H/2)/tan(fovy/2)
    expect(u[25]).toBe(Math.fround(-1.01));                          // 投影 [2][2]
    expect(u[26]).toBe(1);                                            // opacity
    expect(Array.from(u.slice(28, 31))).toEqual(frame.east.map(Math.fround));
    expect(Array.from(u.slice(32, 35))).toEqual(frame.north.map(Math.fround));
    expect(Array.from(u.slice(36, 39))).toEqual(frame.up.map(Math.fround));
    expect(Array.from(u.slice(40, 43))).toEqual([1, 0, 0]);          // camera.right
    expect(Array.from(u.slice(44, 47))).toEqual([0, 0, 1]);          // camera.up
    expect(Math.hypot(u[48], u[49], u[50])).toBeCloseTo(1, 6);
    expect(u[51]).toBe(48);
    expect(Array.from(u.slice(52, 55))).toEqual([0.08, 0.38, 0.85].map(Math.fround));
    expect(u[55]).toBeCloseTo(0.3, 6);
    expect(Array.from(u.slice(56, 59))).toEqual([0.8, 0.95, 1].map(Math.fround));
    expect(u[59]).toBeCloseTo(0.55, 6);
    expect(u[60]).toBeCloseTo(0.8, 6);
    expect(u[61]).toBeCloseTo(0.78, 6);
    p.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
    expect(h.textures.every((t) => t.destroyed)).toBe(true);
  });

  it('resize：重建深度纹理（旧纹理销毁、新尺寸生效）；同尺寸幂等；非法尺寸抛错；首帧用 resize 后的尺寸', () => {
    const h = makeHarness();
    const fluid = new SphFluid({ count: 8 });
    const p = new SphFluidPass(h.ctx, fluid, frame);
    p.prepare();
    const depth0 = h.textures.find((t) => t.label === 'SphFluidPass.Depth')!;
    p.resize(800, 600);
    expect(p.depthSize).toEqual([800, 600]);
    expect(depth0.destroyed).toBe(true);
    const count = h.textures.length;
    p.resize(800, 600);
    expect(h.textures.length).toBe(count);
    p.prepare();
    const depth1 = h.textures.filter((t) => t.label === 'SphFluidPass.Depth');
    expect(depth1.length).toBe(2);
    expect(Array.from(depth1[1].desc.size as Iterable<number>)).toEqual([800, 600, 1]);
    expect(() => p.resize(0, 10)).toThrow(/尺寸须为/);
    expect(() => p.resize(10.5, 10)).toThrow(/尺寸须为/);
    p.updateCamera(fakeCamera());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.renderPassDescs[0].depth!.view!.label).toBe('SphFluidPass.DepthView');
    p.destroy();
    p.resize(10, 10);
    expect(h.textures.filter((t) => t.label === 'SphFluidPass.Depth').every((t) => t.destroyed)).toBe(true);
  });

  it('setTargetFormat 只重建管线；setFluid 换粒子数重建实例 buffer、null 不画；setLightDir 归一化', () => {
    const h = makeHarness();
    const fluid = new SphFluid({ count: 8 });
    const p = new SphFluidPass(h.ctx, fluid, frame);
    p.prepare();
    expect(h.renderPipelines.length).toBe(1);
    const bgCount = h.bgls.length;
    const bufCount = h.buffers.length;
    p.setTargetFormat('rgba16float');
    p.prepare();
    expect(h.renderPipelines.length).toBe(2);
    expect(Array.from((h.renderPipelines[1].fragment as GPUFragmentState).targets!)[0]!.format).toBe('rgba16float');
    expect(h.bgls.length).toBe(bgCount);
    expect(h.buffers.length).toBe(bufCount);
    p.setTargetFormat('rgba16float');
    p.prepare();
    expect(h.renderPipelines.length).toBe(2);
    // 换更多粒子：实例 buffer 重建
    const big = new SphFluid({ count: 64 });
    p.setFluid(big);
    p.prepare();
    expect(buf(h, 'SphFluidPass.Instances')!.size).toBe(64 * 16);
    expect(p.instanceCapacity).toBe(64);
    // 换更少粒子：容量不变，draw 用实际 count
    const small = new SphFluid({ count: 4 });
    p.setFluid(small);
    p.updateCamera(fakeCamera());
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.passes[0].draws).toEqual([6, 4]);
    expect(lastWrite(h, 'SphFluidPass.Instances').f32.length).toBe(16);
    p.setFluid(null);
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.renderPassDescs.length).toBe(1);
    p.show = false;
    p.setFluid(small);
    p.execute(h.encoder, {} as GPUTextureView, 0);
    expect(h.renderPassDescs.length).toBe(1);
    expect(() => p.setLightDir([0, 0, 0])).toThrow(/lightDir/);
    p.setLightDir([3, 0, 0]);
    expect(p.lightDir[0]).toBeCloseTo(1, 12);
    p.destroy();
  });
});
