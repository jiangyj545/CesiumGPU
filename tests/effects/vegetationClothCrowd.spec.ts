import { beforeAll, describe, expect, it, vi } from 'vitest';
import {
  createLcg,
  enuBasis,
  enuToEcefNormalized,
  poissonDiskPoints,
  placeVegetation,
  buildCrossQuads,
  WindSwayPass,
  WIND_SWAY_WGSL,
  WIND_SWAY_UNIFORM_BYTES,
  VEG_FLOATS_PER_VERTEX,
  VEG_VERTEX_BYTES,
  VEG_VERTICES_PER_PLANT,
  VEG_INDICES_PER_PLANT,
  DEFAULT_VEG_PALETTE,
  type CrossQuadsMesh,
} from '../../src/effect/VegetationPlacement';
import { ClothSim, buildClothMesh, CLOTH_FLOATS_PER_VERTEX } from '../../src/effect/ClothSim';
import { CrowdEvacuation, createAgents, type CrowdAgent, type CrowdObstacle } from '../../src/analysis/CrowdEvacuation';
import { ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';
import type { Camera } from '../../src/scene/Camera';
import type { Context } from '../../src/renderer/Context';
import {
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  ruleSensitivity,
  structDef,
} from '../shaders/wgslUniformLayout';

/**
 * 任务包 H — 植被 / 布料 / 人群（纯 CPU / 字符串 / 记录型桩 device，桩范式沿用
 * tests/cfdGeoSlice.spec.ts）：
 *   1. 植被：泊松盘最小间距、簇采样在 bounds 内、确定性、排除区外无点、交叉面片
 *      顶点数 = 4×count×2、贴地（与 f64 公式复算逐位一致）、WGSL 摆动项、
 *      WindSwayPass 的 VBO / IBO / 144 B UBO / BGL / 管线布局 / execute 上传与
 *      drawIndexed 数量 / 上传 UBO 回放着色器公式 ≡ 绝对投影 / 深度来源 bind group / setTargetFormat 只重建管线；
 *   2. 布料：约束计数、无风静止收敛、重力下垂方向、钉住行不动、确定性、能量不增、
 *      双面网格顶点数与绕序、非法入参抛错；
 *   3. 人群：确定性、最终全部撤离、无 NaN、速度不超上限、出口在障碍内时抛错、
 *      createAgents 避障与范围、reset。
 */

// ── GPU 常量（node 环境注入，取 WebGPU 规范真值）────────────────────────────
const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;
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
interface PassRec {
  setPipeline: ReturnType<typeof vi.fn>;
  setBindGroup: ReturnType<typeof vi.fn>;
  setVertexBuffer: ReturnType<typeof vi.fn>;
  setIndexBuffer: ReturnType<typeof vi.fn>;
  drawIndexed: ReturnType<typeof vi.fn>;
  end: ReturnType<typeof vi.fn>;
}
interface MockHarness {
  ctx: Context;
  buffers: BufRec[];
  writes: { label: string; f32: Float32Array }[];
  modules: string[];
  bgls: { label: string | undefined; entries: GPUBindGroupLayoutEntry[] }[];
  bindGroups: { label: string | undefined; entries: GPUBindGroupEntry[] }[];
  renderPipelines: GPURenderPipelineDescriptor[];
  textures: { label: string; desc: GPUTextureDescriptor; views: string[]; destroy: ReturnType<typeof vi.fn> }[];
  encoder: GPUCommandEncoder;
  renderPasses: number;
  pass: PassRec;
  draws: number[];
}

/** 记录型桩 device：buffer / texture / module / BGL / bind group / 管线 / render pass 全留痕。 */
function makeHarness(): MockHarness {
  const h: MockHarness = {
    ctx: null as unknown as Context,
    buffers: [],
    writes: [],
    modules: [],
    bgls: [],
    bindGroups: [],
    renderPipelines: [],
    textures: [],
    encoder: null as unknown as GPUCommandEncoder,
    renderPasses: 0,
    pass: null as unknown as PassRec,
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
      const rec = { label: desc.label ?? '', desc, views: [] as string[], destroy: vi.fn() };
      h.textures.push(rec);
      return {
        label: desc.label,
        createView: (v?: GPUTextureViewDescriptor) => { rec.views.push(v?.label ?? `${desc.label}.View`); return { label: v?.label } as unknown as GPUTextureView; },
        destroy: rec.destroy,
      } as unknown as GPUTexture;
    },
    createShaderModule: (desc: GPUShaderModuleDescriptor): GPUShaderModule => {
      h.modules.push(desc.code as string);
      return { label: desc.label } as unknown as GPUShaderModule;
    },
    createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor): GPUBindGroupLayout => {
      const rec = { label: desc.label, entries: desc.entries as GPUBindGroupLayoutEntry[] };
      h.bgls.push(rec);
      return rec as unknown as GPUBindGroupLayout;
    },
    createPipelineLayout: (desc: GPUPipelineLayoutDescriptor): GPUPipelineLayout => {
      const groups = desc.bindGroupLayouts as (GPUBindGroupLayout | null)[];
      return { label: desc.label, getBindGroupLayout: (i: number) => groups[i] } as unknown as GPUPipelineLayout;
    },
    createRenderPipeline: (desc: GPURenderPipelineDescriptor): GPURenderPipeline => {
      h.renderPipelines.push(desc);
      return { label: desc.label } as unknown as GPURenderPipeline;
    },
    createBindGroup: (desc: GPUBindGroupDescriptor): GPUBindGroup => {
      const rec = { label: desc.label, entries: desc.entries as GPUBindGroupEntry[] };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer: vi.fn((buffer: BufRec, _offset: number, data: BufferSource) => {
        h.writes.push({ label: buffer.label, f32: new Float32Array(data as Float32Array) });
      }),
    },
    features: { has: () => false },
  };
  h.pass = {
    setPipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(), setIndexBuffer: vi.fn(),
    drawIndexed: vi.fn((n: number) => { h.draws.push(n); }), end: vi.fn(),
  };
  h.encoder = {
    beginRenderPass: vi.fn(() => { h.renderPasses += 1; return h.pass; }),
  } as unknown as GPUCommandEncoder;
  h.ctx = {
    initialized: true, device, preferredFormat: 'bgra8unorm', drawingBufferWidth: 640, drawingBufferHeight: 360, writeBuffer: vi.fn(),
  } as unknown as Context;
  return h;
}
const buf = (h: MockHarness, label: string): BufRec | undefined => h.buffers.filter((b) => b.label === label).pop();
const lastWrite = (h: MockHarness, label: string): Float32Array => h.writes.filter((w) => w.label === label).pop()!.f32;
function fakeCamera(): Camera {
  const values = new Float32Array(16);
  for (let i = 0; i < 16; i++) values[i] = i + 0.5;
  return { viewProjectionMatrix: { values }, position: { x: 0.8, y: 0.5, z: 0.3 } } as unknown as Camera;
}

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: TEX_TEXTURE_BINDING, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: STAGE_VERTEX, FRAGMENT: STAGE_FRAGMENT, COMPUTE: 4 };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, MAP_WRITE: 0x02, COPY_SRC: 0x04, COPY_DST: 0x08, INDEX: BUF_INDEX, VERTEX: BUF_VERTEX, UNIFORM: BUF_UNIFORM, STORAGE: 0x80 };
});

const VEG_BOUNDS = { west: 114.286, east: 114.314, south: 30.538, north: 30.558 };
const flatHeight = (): number => 320;

// ── 1. 植被布点 ─────────────────────────────────────────────────────────────

describe('poissonDiskPoints：最小间距 / 确定性 / 非法入参', () => {
  it('任意两点间距 ≥ radius（r=60，2000×2000 m）、确定性', () => {
    const pts = poissonDiskPoints(2000, 2000, 60, createLcg(11));
    expect(pts.length % 2).toBe(0);
    expect(pts.length / 2).toBeGreaterThan(500);
    let minD = Infinity;
    for (let i = 0; i < pts.length / 2; i++) {
      expect(pts[2 * i]).toBeGreaterThanOrEqual(0);
      expect(pts[2 * i]).toBeLessThan(2000);
      for (let j = i + 1; j < pts.length / 2; j++) {
        const d = Math.hypot(pts[2 * i] - pts[2 * j], pts[2 * i + 1] - pts[2 * j + 1]);
        if (d < minD) minD = d;
      }
    }
    expect(minD).toBeGreaterThanOrEqual(60 - 1e-9);
    const pts2 = poissonDiskPoints(2000, 2000, 60, createLcg(11));
    expect(pts2).toEqual(pts);
    expect(poissonDiskPoints(2000, 2000, 60, createLcg(12))).not.toEqual(pts);
    expect(() => poissonDiskPoints(10, 10, 0, createLcg(1))).toThrow(/radiusM/);
    expect(() => poissonDiskPoints(-1, 10, 1, createLcg(1))).toThrow(/尺寸/);
  });
});

describe('placeVegetation：bounds 内 / 确定性 / 排除区 / 簇与背景', () => {
  it('全部点位在 bounds 内，数量精确，scale / rotation / species 在范围内', () => {
    const plants = placeVegetation({ bounds: VEG_BOUNDS, count: 2000, seed: 5 });
    expect(plants).toHaveLength(2000);
    for (const p of plants) {
      expect(p.lon).toBeGreaterThanOrEqual(VEG_BOUNDS.west);
      expect(p.lon).toBeLessThanOrEqual(VEG_BOUNDS.east);
      expect(p.lat).toBeGreaterThanOrEqual(VEG_BOUNDS.south);
      expect(p.lat).toBeLessThanOrEqual(VEG_BOUNDS.north);
      expect(p.scale).toBeGreaterThanOrEqual(0.7);
      expect(p.scale).toBeLessThan(1.3);
      expect(p.rotation).toBeGreaterThanOrEqual(0);
      expect(p.rotation).toBeLessThan(2 * Math.PI);
      expect(p.species).toBeGreaterThanOrEqual(0);
      expect(p.species).toBeLessThan(3);
    }
  });

  it('确定性：同种子逐位一致，不同种子不同', () => {
    const a = placeVegetation({ bounds: VEG_BOUNDS, count: 500, seed: 9 });
    const b = placeVegetation({ bounds: VEG_BOUNDS, count: 500, seed: 9 });
    const c = placeVegetation({ bounds: VEG_BOUNDS, count: 500, seed: 10 });
    expect(b).toEqual(a);
    expect(c).not.toEqual(a);
  });

  it('排除多边形（东北角四分之一矩形）内无点，数量仍精确', () => {
    const poly = [
      [VEG_BOUNDS.west + 0.014, VEG_BOUNDS.south + 0.010],
      [VEG_BOUNDS.east, VEG_BOUNDS.south + 0.010],
      [VEG_BOUNDS.east, VEG_BOUNDS.north],
      [VEG_BOUNDS.west + 0.014, VEG_BOUNDS.north],
    ] as const;
    const plants = placeVegetation({ bounds: VEG_BOUNDS, count: 1500, seed: 4, exclusionPolys: [poly] });
    expect(plants).toHaveLength(1500);
    let inside = 0;
    for (const p of plants) {
      if (p.lon > poly[0][0] && p.lat > poly[0][1]) inside++;
    }
    expect(inside).toBe(0);
    // 排除区外仍有簇点与背景点
    expect(plants.some((p) => p.cluster >= 0)).toBe(true);
    expect(plants.some((p) => p.cluster === -1)).toBe(true);
  });

  it('uniformFraction = 1 → 全背景点；= 0 → 全簇点；排除区覆盖全范围抛错', () => {
    const allUniform = placeVegetation({ bounds: VEG_BOUNDS, count: 300, seed: 2, uniformFraction: 1 });
    expect(allUniform.every((p) => p.cluster === -1)).toBe(true);
    const allCluster = placeVegetation({ bounds: VEG_BOUNDS, count: 300, seed: 2, uniformFraction: 0 });
    expect(allCluster.every((p) => p.cluster >= 0)).toBe(true);
    const all = [[VEG_BOUNDS.west, VEG_BOUNDS.south], [VEG_BOUNDS.east, VEG_BOUNDS.south], [VEG_BOUNDS.east, VEG_BOUNDS.north], [VEG_BOUNDS.west, VEG_BOUNDS.north]] as const;
    expect(() => placeVegetation({ bounds: VEG_BOUNDS, count: 10, exclusionPolys: [all] })).toThrow(/排除区/);
    expect(placeVegetation({ bounds: VEG_BOUNDS, count: 0 })).toEqual([]);
  });

  it('非法入参抛错：count 非整数 / 负数、bounds 反向、clusterRadiusM ≤ 0、uniformFraction > 1', () => {
    expect(() => placeVegetation({ bounds: VEG_BOUNDS, count: 1.5 })).toThrow(/count/);
    expect(() => placeVegetation({ bounds: VEG_BOUNDS, count: -1 })).toThrow(/count/);
    expect(() => placeVegetation({ bounds: { west: 2, south: 0, east: 1, north: 1 }, count: 1 })).toThrow(/west < east/);
    expect(() => placeVegetation({ bounds: VEG_BOUNDS, count: 1, clusterRadiusM: 0 })).toThrow(/clusterRadiusM/);
    expect(() => placeVegetation({ bounds: VEG_BOUNDS, count: 1, uniformFraction: 1.5 })).toThrow(/uniformFraction/);
    expect(() => placeVegetation({ bounds: VEG_BOUNDS, count: 1, speciesCount: 0 })).toThrow(/speciesCount/);
  });
});

// ── 2. 交叉面片几何 ─────────────────────────────────────────────────────────

describe('buildCrossQuads：顶点数 / 贴地 / 颜色 / 参数 / 非法入参', () => {
  const plants = placeVegetation({ bounds: VEG_BOUNDS, count: 400, seed: 21 });

  it('顶点数 = 4×count×2、索引 = 12×count、顶点缓冲 = count×8×44 B，索引全部有效', () => {
    const mesh = buildCrossQuads(plants, flatHeight, { heightM: 5 });
    expect(mesh.plantCount).toBe(400);
    expect(mesh.vertexCount).toBe(4 * 400 * 2);
    expect(VEG_VERTICES_PER_PLANT).toBe(8);
    expect(VEG_INDICES_PER_PLANT).toBe(12);
    expect(VEG_FLOATS_PER_VERTEX).toBe(11);
    expect(VEG_VERTEX_BYTES).toBe(44);
    expect(mesh.vertices).toHaveLength(400 * 8 * 11);
    expect(mesh.vertices.byteLength).toBe(400 * 8 * 44);
    expect(mesh.indices).toHaveLength(400 * 12);
    for (let i = 0; i < mesh.indices.length; i++) {
      expect(mesh.indices[i]).toBeLessThan(mesh.vertexCount);
    }
    for (let i = 0; i < mesh.vertices.length; i++) expect(Number.isFinite(mesh.vertices[i])).toBe(true);
  });

  it('贴地（RTC）：顶点 = (root − mesh.center) + 偏移，加回 center 后与 f64 公式复算一致；径向高度 ±0.01 m', () => {
    const lift = 0.15;
    const mesh = buildCrossQuads(plants, flatHeight, { heightM: 5, widthM: 4, liftM: lift, seed: 3 });
    const c = mesh.center;
    const p0: [number, number, number] = [0, 0, 0];
    const root: [number, number, number] = [0, 0, 0];
    const R = 6378137;
    let maxErrRoot = 0;
    let maxErrTip = 0;
    for (let k = 0; k < plants.length; k++) {
      const p = plants[k];
      ecefFromLonLatHeight(p.lon, p.lat, flatHeight() + lift, root);
      ecefFromLonLatHeight(p.lon, p.lat, 0, p0);
      const rl = Math.hypot(root[0], root[1], root[2]);
      const up = [root[0] / rl, root[1] / rl, root[2] / rl];
      let ex = -up[1], ey = up[0];
      const el = Math.hypot(ex, ey);
      ex /= el; ey /= el;
      const north = [up[1] * 0 - up[2] * ey, up[2] * ex - up[0] * 0, up[0] * ey - up[1] * ex];
      const sp = DEFAULT_VEG_PALETTE[p.species];
      const cr = Math.cos(p.rotation), sr = Math.sin(p.rotation);
      const hw = 0.5 * 4 * sp.widthScale * p.scale / R;
      const hh = 5 * sp.heightScale * p.scale / R;
      for (let q = 0; q < 2; q++) {
        const dir = q === 0
          ? [ex * cr + north[0] * sr, ey * cr + north[1] * sr, 0 * cr + north[2] * sr]
          : [north[0] * cr - ex * sr, north[1] * cr - ey * sr, north[2] * cr - 0 * sr];
        for (let cc = 0; cc < 4; cc++) {
          const u = cc & 1, v = cc >> 1;
          const sx = (u === 0 ? -hw : hw);
          const sz = v * hh;
          const o = (k * 8 + q * 4 + cc) * 11;
          // RTC：顶点存相对 center 的 f32 偏移（引擎实现 `(root − center) + dir·sx + up·sz` 各步 f32）
          const wantRel = [
            (root[0] - c[0]) + dir[0] * sx + up[0] * sz,
            (root[1] - c[1]) + dir[1] * sx + up[1] * sz,
            (root[2] - c[2]) + dir[2] * sx + up[2] * sz,
          ];
          expect(mesh.vertices[o]).toBe(Math.fround(wantRel[0]));
          expect(mesh.vertices[o + 1]).toBe(Math.fround(wantRel[1]));
          expect(mesh.vertices[o + 2]).toBe(Math.fround(wantRel[2]));
          // 加回 center 得绝对坐标（f32 容差 1e-7 ≈ 0.6 m 归一化，相对偏移量级 1e-3 下 f32 精确）
          const abs = [mesh.vertices[o] + c[0], mesh.vertices[o + 1] + c[1], mesh.vertices[o + 2] + c[2]];
          const wantAbs = [root[0] + dir[0] * sx + up[0] * sz, root[1] + dir[1] * sx + up[1] * sz, root[2] + dir[2] * sx + up[2] * sz];
          expect(Math.abs(abs[0] - wantAbs[0])).toBeLessThan(1e-7);
          expect(Math.abs(abs[1] - wantAbs[1])).toBeLessThan(1e-7);
          expect(Math.abs(abs[2] - wantAbs[2])).toBeLessThan(1e-7);
          // f64 复算径向高度：根 = 地面 + lift（±0.01 m），尖 = 地面 + lift + 株高
          const r0 = Math.hypot(p0[0], p0[1], p0[2]);
          const hWant = flatHeight() + lift + 5 * sp.heightScale * p.scale * v;
          const hGot = (Math.hypot(wantAbs[0], wantAbs[1], wantAbs[2]) / r0 - 1) * R;
          if (v === 0) maxErrRoot = Math.max(maxErrRoot, Math.abs(hGot - hWant));
          else maxErrTip = Math.max(maxErrTip, Math.abs(hGot - hWant));
          // params / color
          expect(mesh.vertices[o + 3]).toBe(u);
          expect(mesh.vertices[o + 4]).toBe(v);
          expect(mesh.vertices[o + 10]).toBe(1);
          const col = v === 0 ? sp.base : sp.tip;
          expect([mesh.vertices[o + 7], mesh.vertices[o + 8], mesh.vertices[o + 9]]).toEqual([Math.fround(col[0]), Math.fround(col[1]), Math.fround(col[2])]);
        }
      }
    }
    expect(maxErrRoot).toBeLessThan(0.01);
    expect(maxErrTip).toBeLessThan(0.02);
  });

  it('同株两片 quad 正交（宽 quad 压过 f32 量化），swayAmp 与相位随种子确定', () => {
    // 顶点是绝对归一化 ECEF f32（ULP ≈ 6e-8 ≈ 0.4 m）：用 4 km 宽的 quad 让边长远大于量化步长
    const wide = buildCrossQuads(plants, flatHeight, { heightM: 5, widthM: 4000, swayM: 0.6, seed: 8 });
    const mesh = buildCrossQuads(plants, flatHeight, { heightM: 5, widthM: 4, swayM: 0.6, seed: 8 });
    const mesh2 = buildCrossQuads(plants, flatHeight, { heightM: 5, widthM: 4, swayM: 0.6, seed: 8 });
    expect(mesh2.vertices).toEqual(mesh.vertices);
    const v = wide.vertices;
    for (let k = 0; k < 20; k++) {
      const a = (k * 8 + 0) * 11, b = (k * 8 + 1) * 11;     // quad 1 的根两点
      const c = (k * 8 + 4) * 11, d = (k * 8 + 5) * 11;     // quad 2 的根两点
      const d1 = [v[b] - v[a], v[b + 1] - v[a + 1], v[b + 2] - v[a + 2]];
      const d2 = [v[d] - v[c], v[d + 1] - v[c + 1], v[d + 2] - v[c + 2]];
      const dot = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2];
      const l1 = Math.hypot(...d1), l2 = Math.hypot(...d2);
      expect(Math.abs(dot / (l1 * l2))).toBeLessThan(2e-3);
      // 两片 quad 等宽、同根：两片左根点相距 √2·半宽 = (√2/2)·边长
      expect(l1 / l2).toBeCloseTo(1, 3);
      expect(Math.hypot(v[a] - v[c], v[a + 1] - v[c + 1], v[a + 2] - v[c + 2]) / l1).toBeCloseTo(Math.SQRT1_2, 2);
    }
    const m = mesh.vertices;
    for (let k = 0; k < 20; k++) {
      const a = (k * 8 + 0) * 11;
      expect(m[a + 6]).toBeGreaterThan(0);                        // swayAmp > 0
      expect(m[a + 5]).toBe(m[(k * 8 + 7) * 11 + 5]);            // 同株相位一致
    }
  });

  it('非法入参抛错：heightAt 返回 NaN、palette 空、heightM ≤ 0、plants 非法', () => {
    expect(() => buildCrossQuads(plants.slice(0, 1), () => Number.NaN)).toThrow(/非有限数/);
    expect(() => buildCrossQuads(plants.slice(0, 1), flatHeight, { palette: [] })).toThrow(/palette/);
    expect(() => buildCrossQuads(plants.slice(0, 1), flatHeight, { heightM: 0 })).toThrow(/heightM/);
    expect(() => buildCrossQuads(plants.slice(0, 1), flatHeight, { alpha: 2 })).toThrow(/alpha/);
    expect(() => buildCrossQuads(null as unknown as typeof plants, flatHeight)).toThrow(/plants/);
    expect(() => buildCrossQuads(plants.slice(0, 1), undefined as unknown as () => number)).toThrow(/heightAt/);
    expect(() => buildCrossQuads([{ lon: Number.NaN, lat: 0, scale: 1, rotation: 0, species: 0, cluster: -1 }], flatHeight)).toThrow(/经纬度/);
  });
});

// ── 3. WGSL / WindSwayPass ──────────────────────────────────────────────────

describe('WGSL：摆动项 / 深度手工遮挡 / uniform 布局', () => {
  it('顶点着色器相机相对路径（relCenter + pos → 投影）+ 绝对位置只给 up / 阵风相位；sin(time·speed + phase + world.x·900) 摆动项并乘 uv.y（根部不动）；片元 textureLoad 深度 + discard', () => {
    // 投影走相机相对量
    expect(WIND_SWAY_WGSL).toContain('let rel = sway.relCenter.xyz + v.pos;');
    expect(WIND_SWAY_WGSL).toContain('out.pos = sway.viewProj * vec4<f32>(p, 1.0);');
    // 地心径向 up 与阵风空间相位取绝对位置（centerAbs + pos），不得用相机相对量 rel——
    // 否则 up 变成「相机 → 植株」方向、阵风相位随飞行漂移
    expect(WIND_SWAY_WGSL).toContain('let worldPos = sway.centerAbs.xyz + v.pos;');
    expect(WIND_SWAY_WGSL).toContain('let up = normalize(worldPos);');
    expect(WIND_SWAY_WGSL).not.toContain('normalize(rel)');
    expect(WIND_SWAY_WGSL).toContain('let wave = sin(sway.params.x * sway.params.y + v.params.z + worldPos.x * 900.0);');
    expect(WIND_SWAY_WGSL).not.toContain('rel.x * 900.0');
    expect(WIND_SWAY_WGSL).toContain('let amp = v.params.w * v.params.y * sway.windDir.w;');
    expect(WIND_SWAY_WGSL).toContain('let p = rel + (sway.windDir.xyz + up * 0.35) * (wave + flutter) * amp;');
    expect(WIND_SWAY_WGSL).toContain('out.pos = sway.viewProj * vec4<f32>(p, 1.0);');
    expect(WIND_SWAY_WGSL).toContain('@group(0) @binding(1) var depthTex : texture_depth_2d;');
    expect(WIND_SWAY_WGSL).toContain('let sceneZ = textureLoad(depthTex, vec2<i32>(in.pos.xy), 0);');
    expect(WIND_SWAY_WGSL).toContain('if (in.pos.z > sceneZ + sway.params.z) { discard; }');
    expect(WIND_SWAY_WGSL).toContain('mix(sway.colors.x, sway.colors.y, in.uv.y)');
    expect(WIND_SWAY_WGSL).not.toContain('storage');
  });

  it('WindSwayUniforms 144 B，偏移 viewProj 0 / windDir 64 / params 80 / colors 96 / relCenter 112 / centerAbs 128，两种 vec2 对齐规则布局一致', () => {
    expect(WIND_SWAY_UNIFORM_BYTES).toBe(144);
    const defs = collectWgslDefs(blankWgslComments(WIND_SWAY_WGSL));
    const def = structDef(defs, 'WindSwayUniforms');
    const sens = ruleSensitivity(def, defs);
    expect(isRuleSensitive(sens)).toBe(false);
    expect(sens.layouts.current.size).toBe(144);
    expect(sens.layouts.current.offsets).toEqual({ viewProj: 0, windDir: 64, params: 80, colors: 96, relCenter: 112, centerAbs: 128 });
  });
  // TargetFormatAware 协议本身由 tests/effect/targetFormatProtocol.spec.ts 全仓通扫守卫（本文件在 src/effect 下）
});

describe('WindSwayPass：GPU 资源 / execute / 深度来源 / setTargetFormat', () => {
  const plants = placeVegetation({ bounds: VEG_BOUNDS, count: 64, seed: 1 });
  const mesh: CrossQuadsMesh = buildCrossQuads(plants, flatHeight, { heightM: 5 });

  it('null 上下文构造 + prepare + execute + destroy 不抛', () => {
    const pass = new WindSwayPass(null, mesh);
    expect(pass.plantCount).toBe(64);
    expect(pass.drawnPlantCount).toBe(64);
    expect(pass.vertexBytes).toBe(64 * 8 * 44);
    expect(() => pass.prepare()).not.toThrow();
    expect(() => pass.execute({} as GPUCommandEncoder, {} as GPUTextureView, 0)).not.toThrow();
    expect(pass.hasDepthSource).toBe(false);
    expect(() => pass.destroy()).not.toThrow();
    expect(() => pass.destroy()).not.toThrow();
  });

  it('GPU 资源：VBO = count×8×44 B、IBO = count×12×4 B（uint32）、144 B UBO、BGL（uniform VERTEX|FRAGMENT + depth FRAGMENT）、管线 stride 44 / 三属性 / alpha 混合 / 无剔除', () => {
    const h = makeHarness();
    const pass = new WindSwayPass(h.ctx, mesh, { windDir: [0, 2, 0], windStrength: 2, windSpeed: 3, rootAlpha: 0.8, tipAlpha: 0.2, sideSoftness: 0.5, opacity: 0.9, depthBiasNdc: 1e-6 });
    pass.prepare();
    expect(pass.windDir).toEqual([0, 1, 0]);                  // 归一化
    expect(buf(h, 'WindSwayPass.Vertices')!.size).toBe(64 * 8 * 44);
    expect(buf(h, 'WindSwayPass.Vertices')!.usage! & BUF_VERTEX).toBeTruthy();
    expect(buf(h, 'WindSwayPass.Vertices')!.usage! & 0x08).toBeTruthy();   // COPY_DST
    expect(buf(h, 'WindSwayPass.Indices')!.size).toBe(64 * 12 * 4);
    expect(buf(h, 'WindSwayPass.Indices')!.usage! & BUF_INDEX).toBeTruthy();
    expect(buf(h, 'WindSwayPass.Uniforms')!.size).toBe(144);
    expect(lastWrite(h, 'WindSwayPass.Vertices')).toEqual(mesh.vertices);
    const bgl = h.bgls.find((b) => b.label === 'WindSwayPass.BGL')!;
    expect(bgl.entries.map((e) => e.binding)).toEqual([0, 1]);
    expect(bgl.entries[0].visibility! & STAGE_VERTEX).toBeTruthy();
    expect(bgl.entries[0].visibility! & STAGE_FRAGMENT).toBeTruthy();
    expect(bgl.entries[1].texture).toEqual({ sampleType: 'depth' });
    expect(h.textures.find((t) => t.label === 'WindSwayPass.PlaceholderDepth')!.desc.format).toBe('depth32float');
    const pipe = h.renderPipelines.find((p) => p.label === 'WindSwayPass.Pipeline')!;
    const targets = Array.from((pipe.fragment as GPUFragmentState).targets ?? []);
    expect(targets[0]!.format).toBe('bgra8unorm');
    const blend = targets[0]!.blend!;
    expect(blend.color).toEqual({ srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    expect(blend.alpha).toEqual({ srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    expect(pipe.primitive).toEqual({ topology: 'triangle-list', cullMode: 'none' });
    expect(pipe.depthStencil).toBeUndefined();                  // 无深度附件（手工遮挡）
    const vb = Array.from((pipe.vertex as GPUVertexState).buffers ?? [])[0]!;
    expect(vb.arrayStride).toBe(44);
    expect(vb.attributes).toEqual([
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x4' },
      { shaderLocation: 2, offset: 28, format: 'float32x4' },
    ]);
    expect(h.modules.some((m) => m === WIND_SWAY_WGSL)).toBe(true);
    pass.destroy();
    expect(h.buffers.every((b) => b.destroyed)).toBe(true);
    expect(h.textures.every((t) => t.destroy.mock.calls.length === 1)).toBe(true);
  });

  it('execute：无相机不画；有相机 → 1 个 render pass + drawIndexed(count×12)，UBO = viewProj′(平移列 = VP·camPos) + windDir + (time, speed, bias, 深度测试标志) + (rootAlpha, tipAlpha, side, opacity) + relCenter', () => {
    const h = makeHarness();
    const pass = new WindSwayPass(h.ctx, mesh, { windDir: [1, 1, 0], windStrength: 1.5, windSpeed: 2.5, rootAlpha: 0.9, tipAlpha: 0.3, sideSoftness: 0.4, opacity: 0.85, depthBiasNdc: 2e-7 });
    const target = {} as GPUTextureView;
    pass.execute(h.encoder, target, 1);
    expect(h.renderPasses).toBe(0);
    const cam = fakeCamera();
    pass.updateCamera(cam);
    pass.execute(h.encoder, target, 12.5);
    expect(h.renderPasses).toBe(1);
    expect(h.draws).toEqual([64 * 12]);
    expect(h.pass.setIndexBuffer.mock.calls[0][1]).toBe('uint32');
    const u = lastWrite(h, 'WindSwayPass.Uniforms');
    expect(u).toHaveLength(36);
    const mv = cam.viewProjectionMatrix.values;
    expect(Array.from(u.subarray(0, 12))).toEqual(Array.from(mv.subarray(0, 12)));           // 前三列照抄
    const cp = cam.position;
    const camClip = [0, 1, 2, 3].map((i) => Math.fround(mv[i] * cp.x + mv[i + 4] * cp.y + mv[i + 8] * cp.z + mv[i + 12]));
    expect(Array.from(u.subarray(12, 16))).toEqual(camClip);                                  // 平移列 = VP·(camPos, 1)
    const s = Math.SQRT1_2;
    expect(Array.from(u.subarray(16, 20))).toEqual([Math.fround(s), Math.fround(s), 0, 1.5]);
    expect(Array.from(u.subarray(20, 24))).toEqual([12.5, 2.5, Math.fround(2e-7), 0]);   // 无深度来源 → 标志 0
    expect(Array.from(u.subarray(24, 28))).toEqual([0.9, 0.3, 0.4, 0.85].map(Math.fround));
    const c = mesh.center;
    expect(Array.from(u.subarray(28, 32))).toEqual([c[0] - cp.x, c[1] - cp.y, c[2] - cp.z, 0].map(Math.fround));
    expect(Array.from(u.subarray(32, 36))).toEqual([c[0], c[1], c[2], 0].map(Math.fround));   // centerAbs = 绝对中心
    // 公共字段即时生效 + setPlantCount 改 draw 数
    pass.windStrength = 3;
    pass.setPlantCount(10);
    pass.execute(h.encoder, target, 13);
    expect(h.draws).toEqual([64 * 12, 10 * 12]);
    expect(lastWrite(h, 'WindSwayPass.Uniforms')[19]).toBe(3);
    expect(() => pass.setPlantCount(65)).toThrow(/setPlantCount/);
    expect(pass.drawnPlantCount).toBe(10);
    pass.show = false;
    pass.execute(h.encoder, target, 14);
    expect(h.renderPasses).toBe(2);
    pass.setPlantCount(0);
    pass.show = true;
    pass.execute(h.encoder, target, 15);
    expect(h.renderPasses).toBe(2);
    pass.destroy();
  });

  it('上传的 UBO 回放着色器公式（逐步 f32）：相机相对投影 ≡ 绝对投影 VP·(center + pos, 1)；centerAbs + pos 的 up ≡ CPU 地心径向；阵风相位不随相机移动', () => {
    const f = Math.fround;
    const h = makeHarness();
    // 风强 0：着色器 p = rel（摆动项幅值为 0），只核对位置路径
    const pass = new WindSwayPass(h.ctx, mesh, { windStrength: 0 });
    const cam = fakeCamera();
    const mv = cam.viewProjectionMatrix.values;
    const run = (): Float32Array => {
      pass.updateCamera(cam);
      pass.execute(h.encoder, {} as GPUTextureView, 3);
      return lastWrite(h, 'WindSwayPass.Uniforms');
    };
    const u = run();
    const verts = mesh.vertices;
    let worstRel = 0;
    let worstUp = 0;
    const vPos = [0, 0, 0];
    for (let k = 0; k < mesh.vertexCount; k++) {
      const o = k * VEG_FLOATS_PER_VERTEX;
      vPos[0] = verts[o]; vPos[1] = verts[o + 1]; vPos[2] = verts[o + 2];
      // 着色器：rel = relCenter + pos（f32）→ clip = viewProj′ · (rel, 1)（f32 逐步）
      const rel = [f(u[28] + vPos[0]), f(u[29] + vPos[1]), f(u[30] + vPos[2])];
      const clipShader = [0, 1, 2, 3].map((i) =>
        f(f(f(f(u[i] * rel[0]) + f(u[i + 4] * rel[1])) + f(u[i + 8] * rel[2])) + u[i + 12]));
      // CPU f64 真值：clip = VP · (center + pos, 1)（center 是 mesh.center 的 f64 原值）
      const c = mesh.center;
      const wx = c[0] + vPos[0], wy = c[1] + vPos[1], wz = c[2] + vPos[2];
      const clipExact = [0, 1, 2, 3].map((i) => mv[i] * wx + mv[i + 4] * wy + mv[i + 8] * wz + mv[i + 12]);
      for (let i = 0; i < 4; i++) {
        // 平移列自身是 f32（与引擎读 f32 矩阵同源），所以相对误差按平移列量级兜底
        const scale = Math.max(Math.abs(clipExact[i]), Math.abs(u[i + 12]), 1e-3);
        worstRel = Math.max(worstRel, Math.abs(clipShader[i] - clipExact[i]) / scale);
      }
      // 着色器：worldPos = centerAbs + pos（f32）→ up = normalize(worldPos)
      const wp = [f(u[32] + vPos[0]), f(u[33] + vPos[1]), f(u[34] + vPos[2])];
      const wl = Math.hypot(wp[0], wp[1], wp[2]);
      // CPU f64：地心径向 = normalize(root)（buildCrossQuads 的 up）= normalize(center + pos − 横向偏移 − 轴向偏移)
      //           —— 根顶点（uv = (0, 0)）没有偏移，直接比根顶点
      if (verts[o + 3] === 0 && verts[o + 4] === 0) {
        const rl = Math.hypot(wx, wy, wz);
        const dot = (wp[0] * wx + wp[1] * wy + wp[2] * wz) / (wl * rl);
        worstUp = Math.max(worstUp, 1 - dot);
      }
    }
    // f32 逐步舍入（6 次乘加）+ 平移列 f32 量化：相对误差远小于 1e-5
    expect(worstRel).toBeLessThan(1e-5);
    expect(worstUp).toBeLessThan(1e-12);
    // 相机移动：relCenter 变、centerAbs 不变（阵风相位 world.x·900 与 up 不随相机漂移）
    const cam2 = fakeCamera();
    cam2.position = { x: cam.position.x + 0.01, y: cam.position.y - 0.02, z: cam.position.z + 0.005 };
    pass.updateCamera(cam2);
    pass.execute(h.encoder, {} as GPUTextureView, 3);
    const u2 = lastWrite(h, 'WindSwayPass.Uniforms');
    expect(u2[28]).not.toBe(u[28]);
    expect(Array.from(u2.subarray(32, 36))).toEqual(Array.from(u.subarray(32, 36)));
    pass.destroy();
  });

  it('深度来源：接上后 bind group 挂 depthView、UBO 标志 = 1；视图身份变化才重建 bind group；摘除后挂占位', () => {
    const h = makeHarness();
    const pass = new WindSwayPass(h.ctx, mesh);
    pass.prepare();
    let depthView = { label: 'depth#1' } as unknown as GPUTextureView;
    const source = { textures: { depthView } };
    pass.setDepthSource(source);
    expect(pass.hasDepthSource).toBe(true);
    pass.updateCamera(fakeCamera());
    pass.execute(h.encoder, {} as GPUTextureView, 0);
    pass.execute(h.encoder, {} as GPUTextureView, 1);
    const real = h.bindGroups.filter((b) => b.label === 'WindSwayPass.BindGroup');
    expect(real).toHaveLength(1);                                // 同视图不重建
    expect(real[0].entries[1].resource).toBe(depthView);
    expect(lastWrite(h, 'WindSwayPass.Uniforms')[23]).toBe(1);
    depthView = { label: 'depth#2' } as unknown as GPUTextureView;
    (source.textures as { depthView: GPUTextureView }).depthView = depthView;
    pass.execute(h.encoder, {} as GPUTextureView, 2);
    expect(h.bindGroups.filter((b) => b.label === 'WindSwayPass.BindGroup')).toHaveLength(2);
    expect(h.bindGroups.filter((b) => b.label === 'WindSwayPass.BindGroup')[1].entries[1].resource).toBe(depthView);
    pass.setDepthSource(null);
    expect(pass.hasDepthSource).toBe(false);
    pass.execute(h.encoder, {} as GPUTextureView, 3);
    expect(lastWrite(h, 'WindSwayPass.Uniforms')[23]).toBe(0);
    expect(h.bindGroups.some((b) => b.label === 'WindSwayPass.PlaceholderBindGroup')).toBe(true);
    // depthTest=false 时即使有来源也不做
    pass.setDepthSource({ textures: { depthView } });
    pass.depthTest = false;
    pass.execute(h.encoder, {} as GPUTextureView, 4);
    expect(lastWrite(h, 'WindSwayPass.Uniforms')[23]).toBe(0);
    // 【回归守卫 2026-12-05】关→开（同一 depthView）必须重新挂真实深度组，不能复用占位组：
    // 旧实现 execute 把 _bindGroup 覆盖成占位组但不清 _lastDepthView → 再开时 _syncBindGroup
    // 因视图身份相同直接返回占位组 → 着色器拿 1×1 占位深度比对 → 植被全部静默消失（真机实证）
    pass.depthTest = true;
    pass.execute(h.encoder, {} as GPUTextureView, 5);
    expect(lastWrite(h, 'WindSwayPass.Uniforms')[23]).toBe(1);
    const active = (pass as unknown as { _bindGroup: GPUBindGroup })._bindGroup;
    expect(active.label).toBe('WindSwayPass.BindGroup');
    expect(active.entries[1].resource).toBe(depthView);
    expect(h.bindGroups.filter((b) => b.label === 'WindSwayPass.BindGroup')).toHaveLength(2); // 复用缓存未重建
    // 摘除→重挂同一来源：同样必须恢复真实深度组
    pass.setDepthSource(null);
    pass.execute(h.encoder, {} as GPUTextureView, 6);
    expect(lastWrite(h, 'WindSwayPass.Uniforms')[23]).toBe(0);
    pass.setDepthSource({ textures: { depthView } });
    pass.execute(h.encoder, {} as GPUTextureView, 7);
    expect(lastWrite(h, 'WindSwayPass.Uniforms')[23]).toBe(1);
    expect((pass as unknown as { _bindGroup: GPUBindGroup })._bindGroup.label).toBe('WindSwayPass.BindGroup');
    pass.destroy();
  });

  it('setTargetFormat 只重建管线（bind group / BGL / buffer 不动），同格式幂等', () => {
    const h = makeHarness();
    const pass = new WindSwayPass(h.ctx, mesh);
    pass.prepare();
    expect(h.renderPipelines).toHaveLength(1);
    const bg = h.bindGroups.length, bgl = h.bgls.length, b = h.buffers.length;
    pass.setTargetFormat('rgba16float');
    pass.prepare();
    expect(h.renderPipelines).toHaveLength(2);
    const t2 = Array.from((h.renderPipelines[1].fragment as GPUFragmentState).targets ?? []);
    expect(t2[0]!.format).toBe('rgba16float');
    expect(h.bindGroups.length).toBe(bg);
    expect(h.bgls.length).toBe(bgl);
    expect(h.buffers.length).toBe(b);
    pass.setTargetFormat('rgba16float');
    pass.prepare();
    expect(h.renderPipelines).toHaveLength(2);
    pass.destroy();
  });

  it('setWindAzimuth：0° = 北、90° = 东（与 enuBasis 一致）；零向量 / 非法构造抛错', () => {
    const h = makeHarness();
    const pass = new WindSwayPass(h.ctx, mesh);
    pass.setWindAzimuth(114.3, 30.5, 90);
    const f = enuBasis(114.3, 30.5);
    expect(pass.windDir[0]).toBeCloseTo(f.east[0], 12);
    expect(pass.windDir[1]).toBeCloseTo(f.east[1], 12);
    expect(pass.windDir[2]).toBeCloseTo(0, 12);
    pass.setWindAzimuth(114.3, 30.5, 0);
    expect(pass.windDir[0]).toBeCloseTo(f.north[0], 12);
    expect(pass.windDir[2]).toBeCloseTo(f.north[2], 12);
    expect(() => pass.setWindDir([0, 0, 0])).toThrow(/非零/);
    expect(() => new WindSwayPass(h.ctx, mesh, { windDir: [Number.NaN, 0, 0] })).toThrow(/windDir/);
    expect(() => new WindSwayPass(h.ctx, mesh, { opacity: 2 })).toThrow(/opacity/);
    expect(() => new WindSwayPass(null, null as unknown as CrossQuadsMesh)).toThrow(/网格/);
    pass.destroy();
  });
});

// ── 4. ENU 工具 ─────────────────────────────────────────────────────────────

describe('enuBasis / enuToEcefNormalized', () => {
  it('正交单位基；100 m 东 / 北 / 上 → 100 m 弦长；u = 椭球高', () => {
    const f = enuBasis(114.312, 30.52);
    const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    expect(Math.abs(dot(f.east, f.north))).toBeLessThan(1e-12);
    expect(Math.abs(dot(f.east, f.up))).toBeLessThan(1e-12);
    expect(Math.abs(dot(f.north, f.up))).toBeLessThan(1e-12);
    expect(Math.hypot(...f.east)).toBeCloseTo(1, 12);
    expect(Math.hypot(...f.north)).toBeCloseTo(1, 12);
    expect(Math.hypot(...f.up)).toBeCloseTo(1, 12);
    const o = enuToEcefNormalized(114.312, 30.52, 0, 0, 0);
    const e = enuToEcefNormalized(114.312, 30.52, 100, 0, 0);
    const n = enuToEcefNormalized(114.312, 30.52, 0, 100, 0);
    const u = enuToEcefNormalized(114.312, 30.52, 0, 0, 100);
    expect(Math.hypot(e[0] - o[0], e[1] - o[1], e[2] - o[2]) * 6378137).toBeCloseTo(100, 6);
    expect(Math.hypot(n[0] - o[0], n[1] - o[1], n[2] - o[2]) * 6378137).toBeCloseTo(100, 6);
    expect(Math.hypot(u[0] - o[0], u[1] - o[1], u[2] - o[2]) * 6378137).toBeCloseTo(100, 6);
    const p0: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight(114.312, 30.52, 0, p0);
    expect(Array.from(o)).toEqual(p0);
    expect(() => enuBasis(Number.NaN, 0)).toThrow(/经纬度/);
    expect(() => enuToEcefNormalized(0, 0, Number.NaN, 0, 0)).toThrow(/有限数/);
  });
});

// ── 5. 布料 ─────────────────────────────────────────────────────────────────

describe('ClothSim：约束 / 收敛 / 下垂 / 钉住 / 确定性 / 能量', () => {
  const NX = 24, NY = 16, S = 0.25;

  it('约束计数：结构 (nx−1)·ny + nx·(ny−1)，剪切 2(nx−1)(ny−1)，弯曲 (nx−2)·ny + nx·(ny−2)', () => {
    const cloth = new ClothSim({ nx: NX, ny: NY, spacingM: S });
    expect(cloth.structuralCount).toBe((NX - 1) * NY + NX * (NY - 1));
    expect(cloth.shearCount).toBe(2 * (NX - 1) * (NY - 1));
    expect(cloth.bendCount).toBe((NX - 2) * NY + NX * (NY - 2));
    expect(cloth.constraintCount).toBe(cloth.structuralCount + cloth.shearCount + cloth.bendCount);
    expect(cloth.particleCount).toBe(NX * NY);
    expect(cloth.positions).toHaveLength(NX * NY * 3);
    expect(cloth.isPinned(3, 0)).toBe(true);
    expect(cloth.isPinned(3, 1)).toBe(false);
  });

  it('无风静止收敛：水平姿态下垂后动能持续衰减，600 步后最大速率 < 1e-2 m/s', () => {
    const cloth = new ClothSim({ nx: NX, ny: NY, spacingM: S, damping: 0.05, initialPose: 'horizontal' });
    let ke60 = 0;
    for (let k = 1; k <= 600; k++) {
      cloth.step(1 / 60);
      if (k === 60) ke60 = cloth.kineticEnergy();
    }
    expect(ke60).toBeGreaterThan(1);
    expect(cloth.kineticEnergy()).toBeLessThan(ke60 / 1e4);
    expect(cloth.maxSpeed()).toBeLessThan(1e-2);
    expect(cloth.time).toBeCloseTo(10, 9);
  });

  it('重力下垂方向正确：底行 z ≈ −(ny−1)·s（±2%）、y ≈ 0；顶行（钉住）位置不变', () => {
    const cloth = new ClothSim({ nx: NX, ny: NY, spacingM: S, damping: 0.05, initialPose: 'horizontal' });
    for (let k = 0; k < 600; k++) cloth.step(1 / 60);
    const p = cloth.positions;
    let zBot = 0, yBot = 0;
    for (let i = 0; i < NX; i++) {
      zBot += p[((NY - 1) * NX + i) * 3 + 2];
      yBot += p[((NY - 1) * NX + i) * 3 + 1];
      expect(p[(0 * NX + i) * 3]).toBe((i - (NX - 1) / 2) * S);   // 顶行 x
      expect(p[(0 * NX + i) * 3 + 1]).toBe(0);
      expect(p[(0 * NX + i) * 3 + 2]).toBe(0);
    }
    zBot /= NX;
    yBot /= NX;
    expect(Math.abs(zBot + (NY - 1) * S)).toBeLessThan(0.02 * (NY - 1) * S);
    expect(Math.abs(yBot)).toBeLessThan(0.05 * (NY - 1) * S);
    // 势能为负（整体在 z=0 下方）
    expect(cloth.potentialEnergy()).toBeLessThan(0);
  });

  it('垂直姿态无风：静止（速率 < 1e-3 m/s），总能量与初值相差 < 1 J（约束投影的微小做功）', () => {
    const cloth = new ClothSim({ nx: 12, ny: 8, spacingM: S });
    const e0 = cloth.totalEnergy();
    for (let k = 0; k < 120; k++) {
      cloth.step(1 / 60);
      expect(Math.abs(cloth.totalEnergy() - e0)).toBeLessThan(1);
    }
    expect(cloth.maxSpeed()).toBeLessThan(1e-3);
  });

  it('钉住行在风下不动（逐位）；钉列同理', () => {
    const cloth = new ClothSim({ nx: 12, ny: 8, spacingM: S });
    const col = new ClothSim({ nx: 12, ny: 8, spacingM: S, pinnedRow: null, pinnedColumn: 5 });
    for (let k = 0; k < 200; k++) {
      cloth.applyWind([0.4, 1, 0.1], 10, k / 60);
      cloth.step(1 / 60);
      col.applyWind([1, 0.3, 0], 10, k / 60);
      col.step(1 / 60);
    }
    const p = cloth.positions;
    for (let i = 0; i < 12; i++) {
      expect(p[i * 3]).toBe((i - 5.5) * S);
      expect(p[i * 3 + 1]).toBe(0);
      expect(p[i * 3 + 2]).toBe(0);
    }
    const q = col.positions;
    const colX = (5 - (12 - 1) / 2) * S;                       // 第 5 列的 x（格心化）
    for (let j = 0; j < 8; j++) {
      expect(q[(j * 12 + 5) * 3]).toBe(colX);
      expect(q[(j * 12 + 5) * 3 + 1]).toBe(0);
      expect(q[(j * 12 + 5) * 3 + 2]).toBe(j === 0 ? 0 : -j * S);   // −0·s = −0 ≠ +0（Object.is）
    }
    expect(col.isPinned(5, 3)).toBe(true);
    expect(col.isPinned(4, 3)).toBe(false);
    // 自由质点确实动了
    let moved = 0;
    for (let k = 0; k < q.length; k++) moved = Math.max(moved, Math.abs(q[k]));
    expect(moved).toBeGreaterThan(0.5);
  });

  it('确定性：两次同参数模拟逐位一致；不同风不同结果', () => {
    const run = (strength: number): Float32Array => {
      const c = new ClothSim({ nx: NX, ny: NY, spacingM: S });
      for (let k = 0; k < 300; k++) { c.applyWind([0.3, 1, 0], strength, k / 60); c.step(1 / 60); }
      return c.getPositions();
    };
    const a = run(8), b = run(8), c = run(6);
    expect(a).toEqual(b);
    expect(c).not.toEqual(a);
    expect(a).toHaveLength(NX * NY * 3);
    for (let i = 0; i < a.length; i++) expect(Number.isFinite(a[i])).toBe(true);
  });

  it('能量不增：水平姿态 + 阻尼，每步总机械能 ≤ 上一步（容差 1e-9）；无阻尼风下能量有界且有限', () => {
    const cloth = new ClothSim({ nx: 16, ny: 10, spacingM: S, damping: 0.05, initialPose: 'horizontal' });
    let prev = cloth.totalEnergy();
    for (let k = 0; k < 300; k++) {
      cloth.step(1 / 60);
      const e = cloth.totalEnergy();
      expect(e).toBeLessThanOrEqual(prev + 1e-9);
      prev = e;
    }
    expect(cloth.totalEnergy()).toBeLessThan(-9.81 * 16 * 10 * 0.5);   // 已下垂
    const flag = new ClothSim({ nx: 16, ny: 10, spacingM: S, damping: 0 });
    let maxV = 0;
    for (let k = 0; k < 600; k++) {
      flag.applyWind([0.3, 1, 0], 12, k / 60);
      flag.step(1 / 60);
      expect(Number.isFinite(flag.totalEnergy())).toBe(true);
      maxV = Math.max(maxV, flag.maxSpeed());
    }
    expect(maxV).toBeLessThan(30);
    expect(flag.totalEnergy()).toBeGreaterThan(-9.81 * 16 * 10 * 4 * S);   // 势能下界：全垂到布长以下
  });

  it('非法入参抛错：nx < 2、damping ≥ 1、pinnedRow 越界、initialPose、dt ≤ 0、零风向、getPositions 缓冲过小', () => {
    expect(() => new ClothSim({ nx: 1, ny: 4 })).toThrow(/nx/);
    expect(() => new ClothSim({ nx: 4, ny: 4, damping: 1 })).toThrow(/damping/);
    expect(() => new ClothSim({ nx: 4, ny: 4, pinnedRow: 4 })).toThrow(/pinnedRow/);
    expect(() => new ClothSim({ nx: 4, ny: 4, pinnedColumn: -1 })).toThrow(/pinnedColumn/);
    expect(() => new ClothSim({ nx: 4, ny: 4, initialPose: 'diag' as 'vertical' })).toThrow(/initialPose/);
    expect(() => new ClothSim({ nx: 4, ny: 4, stiffness: 0 })).toThrow(/stiffness/);
    const cloth = new ClothSim({ nx: 4, ny: 4 });
    expect(() => cloth.step(0)).toThrow(/dt/);
    expect(() => cloth.step(Number.NaN)).toThrow(/dt/);
    expect(() => cloth.applyWind([0, 0, 0], 1, 0)).toThrow(/非零/);
    expect(() => cloth.applyWind([1, 0, 0], Number.NaN, 0)).toThrow(/strength/);
    expect(() => cloth.setPinned(9, 0, true)).toThrow(/索引/);
    expect(() => cloth.getPositions(new Float32Array(new ArrayBuffer(8)))).toThrow(/out 长度/);
    expect(cloth.lastDt).toBe(0);
    expect(cloth.velocity(0, 1)).toEqual([0, 0, 0]);
  });

  it('reset 回到初始姿态、时间清零；unpinAll 后全部自由', () => {
    const cloth = new ClothSim({ nx: 8, ny: 6, spacingM: S, initialPose: 'horizontal' });
    for (let k = 0; k < 100; k++) cloth.step(1 / 60);
    expect(cloth.time).toBeCloseTo(100 / 60, 9);
    cloth.reset();
    expect(cloth.time).toBe(0);
    expect(cloth.maxSpeed()).toBe(0);
    expect(cloth.positions[2]).toBe(0);
    expect(cloth.pinned.some((v) => v !== 0)).toBe(true);
    cloth.unpinAll();
    expect(cloth.pinned.every((v) => v === 0)).toBe(true);
    cloth.step(1 / 60);
    expect(cloth.positions[2]).toBeLessThan(0);
  });
});

describe('buildClothMesh：双面顶点 / 绕序 / 法向 / 余量', () => {
  it('双面：顶点数 = 2·nx·ny、索引 = (nx−1)(ny−1)·12；顶点有限、法向单位长、uv ∈ [0,1]、索引全部有效', () => {
    const cloth = new ClothSim({ nx: 6, ny: 5, spacingM: 0.25 });
    const frame = enuBasis(114.312, 30.52);
    const mesh = buildClothMesh(cloth.positions, 6, 5, frame);
    expect(CLOTH_FLOATS_PER_VERTEX).toBe(8);
    expect(mesh.particleCount).toBe(30);
    expect(mesh.vertexCount).toBe(60);
    expect(mesh.indexCount).toBe(5 * 4 * 12);
    expect(mesh.vertices).toHaveLength(60 * 8);
    expect(mesh.indices).toHaveLength(5 * 4 * 12);
    for (let i = 0; i < mesh.vertices.length; i++) expect(Number.isFinite(mesh.vertices[i])).toBe(true);
    for (let i = 0; i < mesh.indices.length; i++) expect(mesh.indices[i]).toBeLessThan(60);
    for (let v = 0; v < 60; v++) {
      const o = v * 8;
      expect(Math.hypot(mesh.vertices[o + 3], mesh.vertices[o + 4], mesh.vertices[o + 5])).toBeCloseTo(1, 5);
      expect(mesh.vertices[o + 6]).toBeGreaterThanOrEqual(0);
      expect(mesh.vertices[o + 6]).toBeLessThanOrEqual(1);
      expect(mesh.vertices[o + 7]).toBeGreaterThanOrEqual(0);
      expect(mesh.vertices[o + 7]).toBeLessThanOrEqual(1);
    }
    // 正面：第 0 个三角 (a, b, c) 的几何法向 ≈ 顶点法向；背面偏移 n 且绕序反转、法向取反
    const P = (v: number): [number, number, number] => {
      const o = v * 8;
      // 相对偏移（归一化）→ 回局部 ENU 米：用 frame 转置
      const x = mesh.vertices[o], y = mesh.vertices[o + 1], z = mesh.vertices[o + 2];
      return [
        (x * frame.east[0] + y * frame.east[1] + z * frame.east[2]) * 6378137,
        (x * frame.north[0] + y * frame.north[1] + z * frame.north[2]) * 6378137,
        (x * frame.up[0] + y * frame.up[1] + z * frame.up[2]) * 6378137,
      ];
    };
    const a = P(0), b = P(1), c = P(6);
    const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const n = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
    const ln = Math.hypot(...n);
    // 顶点 0 的法向（ECEF）→ ENU 分量
    const o = 0 * 8;
    const nv = [mesh.vertices[o + 3], mesh.vertices[o + 4], mesh.vertices[o + 5]];
    const nl = [
      nv[0] * frame.east[0] + nv[1] * frame.east[1] + nv[2] * frame.east[2],
      nv[0] * frame.north[0] + nv[1] * frame.north[1] + nv[2] * frame.north[2],
      nv[0] * frame.up[0] + nv[1] * frame.up[1] + nv[2] * frame.up[2],
    ];
    expect(n[0] / ln).toBeCloseTo(nl[0], 3);
    expect(n[1] / ln).toBeCloseTo(nl[1], 3);
    expect(n[2] / ln).toBeCloseTo(nl[2], 3);
    expect(nl[1]).toBeCloseTo(1, 3);                                   // 垂直姿态法向 = +y（北）
    expect(mesh.indices.slice(0, 6)).toEqual(new Uint32Array([0, 1, 6, 1, 7, 6]));
    expect(mesh.indices.slice(6, 12)).toEqual(new Uint32Array([30, 36, 31, 31, 36, 37]));
    for (let v = 0; v < 30; v++) {
      expect(mesh.vertices[(30 + v) * 8 + 3]).toBe(-mesh.vertices[v * 8 + 3]);
      expect(mesh.vertices[(30 + v) * 8 + 4]).toBe(-mesh.vertices[v * 8 + 4]);
      expect(mesh.vertices[(30 + v) * 8 + 5]).toBe(-mesh.vertices[v * 8 + 5]);
    }
    // uv：第 0 行 v=1，最后一行 v=0
    expect(mesh.vertices[7]).toBe(1);
    expect(mesh.vertices[(4 * 6) * 8 + 7]).toBe(0);
    expect(mesh.vertices[(5) * 8 + 6]).toBe(1);
  });

  it('单面 / 余量 / 非法入参', () => {
    const cloth = new ClothSim({ nx: 6, ny: 5, spacingM: 0.25 });
    const frame = enuBasis(114.312, 30.52);
    const single = buildClothMesh(cloth.positions, 6, 5, frame, { doubleSided: false });
    expect(single.vertexCount).toBe(30);
    expect(single.indexCount).toBe(5 * 4 * 6);
    const padded = buildClothMesh(cloth.positions, 6, 5, frame, { paddingM: 2 });
    expect(padded.vertexCount).toBe(62);
    expect(padded.vertices).toHaveLength(62 * 8);
    expect(padded.indexCount).toBe(5 * 4 * 12);
    for (let i = single.indices.length; i--;) expect(single.indices[i]).toBeLessThan(30);
    // 余量顶点在 ±(2,2,2) m（ENU）→ |rel| = 2√3 m
    const last = (61) * 8;
    expect(Math.hypot(padded.vertices[last], padded.vertices[last + 1], padded.vertices[last + 2]) * 6378137).toBeCloseTo(2 * Math.sqrt(3), 3);
    expect(() => buildClothMesh(cloth.positions, 1, 5, frame)).toThrow(/nx/);
    expect(() => buildClothMesh(new Float64Array(10), 6, 5, frame)).toThrow(/positions/);
    expect(() => buildClothMesh(cloth.positions, 6, 5, null as unknown as typeof frame)).toThrow(/frame/);
    expect(() => buildClothMesh(cloth.positions, 6, 5, frame, { paddingM: -1 })).toThrow(/paddingM/);
    const bad = Float64Array.from(cloth.positions);
    bad[3] = Number.NaN;
    expect(() => buildClothMesh(bad, 6, 5, frame)).toThrow(/有限数/);
  });
});

// ── 6. 人群 ─────────────────────────────────────────────────────────────────

const PLAZA = { minX: -60, minY: -40, maxX: 60, maxY: 40 };
const OBSTACLES: CrowdObstacle[] = [
  { x: -20, y: 10, hx: 8, hy: 6 },
  { x: 15, y: -12, hx: 10, hy: 5 },
  { x: 5, y: 18, hx: 6, hy: 6 },
];
const EXITS = [{ x: -59, y: 0, r: 3 }, { x: 59, y: 0, r: 3 }];

describe('CrowdEvacuation：确定性 / 全部撤离 / 无 NaN / 限速 / 校验', () => {
  it('确定性：两次同参数运行位置与 timeToClear 逐位一致', () => {
    const run = (): { p: Float64Array; t: number | null } => {
      const c = new CrowdEvacuation({ agents: { count: 120, seed: 3 }, exits: EXITS, obstacles: OBSTACLES, bounds: PLAZA });
      c.run(5000);
      return { p: c.agentPositions(), t: c.timeToClear };
    };
    const a = run(), b = run();
    expect(a.t).not.toBeNull();
    expect(b.t).toBe(a.t);
    expect(b.p).toEqual(a.p);
  });

  it('300 人 2 出口 3 障碍：最终全部撤离（timeToClear 有限且 > 0）、evacuatedCount = 300', () => {
    const crowd = new CrowdEvacuation({ agents: { count: 300, seed: 7 }, exits: EXITS, obstacles: OBSTACLES, bounds: PLAZA });
    expect(crowd.remaining).toBe(300);
    expect(crowd.cleared).toBe(false);
    expect(crowd.timeToClear).toBeNull();
    const steps = crowd.run(6000);
    expect(steps).toBeLessThan(6000);
    expect(crowd.cleared).toBe(true);
    expect(crowd.evacuatedCount).toBe(300);
    expect(crowd.remaining).toBe(0);
    expect(crowd.timeToClear).not.toBeNull();
    expect(crowd.timeToClear!).toBeGreaterThan(0);
    expect(Number.isFinite(crowd.timeToClear!)).toBe(true);
    expect(crowd.timeToClear!).toBeLessThanOrEqual(crowd.time + 1e-12);
    for (const a of crowd.agents) expect(a.evacuated).toBe(true);
    // 清空后再 step 是 no-op
    const t = crowd.time;
    crowd.step();
    expect(crowd.time).toBe(t);
  });

  it('逐步检查：无 NaN、位置在边界内、不在障碍膨胀盒内、速率 ≤ maxSpeed', () => {
    const crowd = new CrowdEvacuation({ agents: { count: 200, seed: 11 }, exits: EXITS, obstacles: OBSTACLES, bounds: PLAZA, maxSpeed: 2 });
    let worst = 0;
    while (!crowd.cleared) {
      crowd.step();
      for (const a of crowd.agents) {
        if (a.evacuated) continue;
        expect(Number.isFinite(a.x) && Number.isFinite(a.y) && Number.isFinite(a.vx) && Number.isFinite(a.vy)).toBe(true);
        expect(a.x).toBeGreaterThanOrEqual(PLAZA.minX);
        expect(a.x).toBeLessThanOrEqual(PLAZA.maxX);
        expect(a.y).toBeGreaterThanOrEqual(PLAZA.minY);
        expect(a.y).toBeLessThanOrEqual(PLAZA.maxY);
        worst = Math.max(worst, Math.hypot(a.vx, a.vy));
        for (const o of OBSTACLES) {
          const inside = Math.abs(a.x - o.x) < o.hx && Math.abs(a.y - o.y) < o.hy;
          expect(inside).toBe(false);
        }
      }
    }
    expect(worst).toBeLessThanOrEqual(2 + 1e-9);
    expect(worst).toBeGreaterThan(0.5);
  });

  it('出口在障碍内 / 出口在边界外 / 无出口 / 质点在边界外 / 质点在障碍内 → 抛错', () => {
    expect(() => new CrowdEvacuation({ agents: { count: 10 }, exits: [{ x: -20, y: 10, r: 2 }], obstacles: OBSTACLES, bounds: PLAZA })).toThrow(/出口 .* 在障碍/);
    expect(() => new CrowdEvacuation({ agents: { count: 10 }, exits: [{ x: 0, y: 10, r: 2 }, { x: -20, y: 10, r: 2 }], obstacles: OBSTACLES, bounds: PLAZA })).toThrow(/出口 .* 在障碍/);
    expect(() => new CrowdEvacuation({ agents: { count: 10 }, exits: [{ x: 70, y: 0, r: 2 }], bounds: PLAZA })).toThrow(/边界外/);
    expect(() => new CrowdEvacuation({ agents: { count: 10 }, exits: [], bounds: PLAZA })).toThrow(/exits/);
    expect(() => new CrowdEvacuation({ agents: { count: 10 }, exits: [{ x: 0, y: 0, r: 0 }], bounds: PLAZA })).toThrow(/r > 0/);
    const outside: CrowdAgent[] = [{ x: 100, y: 0, vx: 0, vy: 0, speed: 1, evacuated: false }];
    expect(() => new CrowdEvacuation({ agents: outside, exits: EXITS, bounds: PLAZA })).toThrow(/边界外/);
    const insideObstacle: CrowdAgent[] = [{ x: -20, y: 10, vx: 0, vy: 0, speed: 1, evacuated: false }];
    expect(() => new CrowdEvacuation({ agents: insideObstacle, exits: EXITS, obstacles: OBSTACLES, bounds: PLAZA })).toThrow(/障碍内/);
    expect(() => new CrowdEvacuation({ agents: [], exits: EXITS, bounds: PLAZA })).toThrow(/不能为空/);
    expect(() => new CrowdEvacuation({ agents: { count: 10 }, exits: EXITS, bounds: PLAZA, dt: 0 })).toThrow(/dt/);
    expect(() => new CrowdEvacuation({ agents: { count: 10 }, exits: EXITS, bounds: PLAZA, kAgent: -1 })).toThrow(/kAgent/);
    expect(() => new CrowdEvacuation({ agents: { count: 10 }, exits: EXITS, bounds: { minX: 1, minY: 0, maxX: 0, maxY: 1 } })).toThrow(/min < max/);
  });

  it('createAgents：数量精确、确定性、在边界内且避开障碍（膨胀 agentRadius + 0.3）、速率在抖动范围内', () => {
    const a = createAgents({ count: 300, seed: 5, speed: 1.4, speedJitter: 0.2 }, PLAZA, OBSTACLES);
    const b = createAgents({ count: 300, seed: 5, speed: 1.4, speedJitter: 0.2 }, PLAZA, OBSTACLES);
    expect(a).toHaveLength(300);
    expect(b).toEqual(a);
    for (const g of a) {
      expect(g.x).toBeGreaterThanOrEqual(PLAZA.minX + 0.3);
      expect(g.x).toBeLessThanOrEqual(PLAZA.maxX - 0.3);
      expect(g.y).toBeGreaterThanOrEqual(PLAZA.minY + 0.3);
      expect(g.y).toBeLessThanOrEqual(PLAZA.maxY - 0.3);
      expect(g.vx).toBe(0);
      expect(g.evacuated).toBe(false);
      expect(g.speed).toBeGreaterThanOrEqual(1.4 * 0.8);
      expect(g.speed).toBeLessThanOrEqual(1.4 * 1.2);
      for (const o of OBSTACLES) {
        expect(Math.abs(g.x - o.x) <= o.hx + 0.3 && Math.abs(g.y - o.y) <= o.hy + 0.3).toBe(false);
      }
    }
    // 最小间距：抖动格心里不会两个质点重叠
    let minD = Infinity;
    for (let i = 0; i < a.length; i++) for (let j = i + 1; j < a.length; j++) minD = Math.min(minD, Math.hypot(a[i].x - a[j].x, a[i].y - a[j].y));
    expect(minD).toBeGreaterThan(0.5);
    expect(() => createAgents({ count: 0 }, PLAZA)).toThrow(/count/);
    expect(() => createAgents({ count: 10, speed: 0 }, PLAZA)).toThrow(/speed/);
    expect(() => createAgents({ count: 10, speedJitter: 2 }, PLAZA)).toThrow(/speedJitter/);
    expect(() => createAgents({ count: 10 }, { minX: 0, minY: 0, maxX: 0, maxY: 1 })).toThrow(/min < max/);
  });

  it('reset 回到初始位置与计数', () => {
    const crowd = new CrowdEvacuation({ agents: { count: 100, seed: 2 }, exits: EXITS, obstacles: OBSTACLES, bounds: PLAZA });
    const p0 = crowd.agentPositions();
    crowd.run(400);
    expect(crowd.evacuatedCount).toBeGreaterThan(0);
    crowd.reset();
    expect(crowd.evacuatedCount).toBe(0);
    expect(crowd.remaining).toBe(100);
    expect(crowd.time).toBe(0);
    expect(crowd.timeToClear).toBeNull();
    expect(crowd.agentPositions()).toEqual(p0);
    for (const a of crowd.agents) expect(a.vx).toBe(0);
    expect(() => crowd.run(-1)).toThrow(/maxSteps/);
  });
});
