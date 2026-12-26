import { beforeAll, describe, expect, it, vi } from 'vitest';
import {
  LENS_DROPLETS_SHADER,
  LENS_DROPLETS_UNIFORM_BYTES,
  LENS_DROPLETS_UNIFORM_FLOATS,
  LENS_DROPLET_BEAD_DENSITY_MAX,
  LENS_DROPLET_BEAD_DENSITY_MIN,
  LENS_DROPLET_BEAD_OFFSET_MAX,
  LENS_DROPLET_BEAD_RADIUS_MAX,
  LENS_DROPLET_BEAD_RADIUS_MIN,
  LENS_DROPLET_BEAD_SLIDE_MAX,
  LENS_DROPLET_BEAD_WOBBLE,
  LENS_DROPLET_DOME_SLOPE,
  LENS_DROPLET_ELEVATION_MAX,
  LENS_DROPLET_ELEVATION_MIN,
  LENS_DROPLET_GRID_CELLS,
  LENS_DROPLET_REFRACTION_PX,
  LENS_DROPLET_SNOW_COEFFICIENT,
  LENS_DROPLET_SPEC_GAIN,
  LENS_DROPLET_SPEC_POW,
  LENS_DROPLET_STREAK_COLS,
  LENS_DROPLET_STREAK_DENSITY_MAX,
  LENS_DROPLET_STREAK_DENSITY_MIN,
  LENS_DROPLET_STREAK_RADIUS_MAX,
  LENS_DROPLET_STREAK_RADIUS_MIN,
  LENS_DROPLET_STREAK_ROWS,
  LENS_DROPLET_STREAK_TAIL_ELONG,
  LENS_DROPLET_STREAK_TAIL_GATE1,
  LENS_DROPLET_STREAK_TAIL_GATE2,
  LENS_DROPLET_STREAK_TAIL_GAP,
  LENS_DROPLET_STREAK_TAIL_RX1,
  LENS_DROPLET_STREAK_TAIL_RX2,
  LENS_DROPLET_DISPERSION_PX,
  LENS_DROPLET_REFR_GAIN,
  LENS_DROPLET_GRAD_BASE,
  LENS_DROPLET_GRAD_NY,
  LENS_DROPLET_DARK_CLAMP,
  LENS_DROPLET_CORE_SOFT,
  LENS_DROPLET_BLUR_PX,
  LENS_DROPLET_RIM_POW,
  LENS_DROPLET_FRESNEL_GAIN,
  LENS_DROPLET_ZOOM_PULL,
  LENS_DROPLET_REFR_MAX_PX,
  LENS_DROPLET_SPEC2_POW,
  LENS_DROPLET_SPEC2_GAIN,
  LensDroplets,
  lensCameraElevationDot,
  lensDomeNormal,
  lensDropletCell,
  lensDropletIntensity,
  lensHash21,
  lensSmoothstep,
} from '../../src/effect/LensDroplets';
import { FULLSCREEN_VS } from '../../src/shaders/postprocess/Fullscreen';
import type { Context } from '../../src/renderer/Context';

/**
 * 轨 D · W7 LensDroplets 单测（CPU 纯函数 + 记录型桩 device；不跑真 GPU / naga）。
 *
 * 六属性（状态 / 转移 / 前置条件 / 后置条件 / 不变量 / 活性）：
 *  - 强度纯函数 lensDropletIntensity：值域 [0,1] 不变量、rain=0 恒 0、对雨强 / 仰角单调不减、
 *    雪系数 0、缺省仰角按全暴露；
 *  - 水滴布局纯函数（lensHash21 / lensDropletCell / lensDomeNormal）：确定性、有界、圆顶法线单位长、
 *    占格概率随强度单调升、随时间运动（活性：相位持续推进）；
 *  - 类协议：show 缺省 true、taaLayer 'post'、setTargetFormat 同格式幂等、resize、updateCamera 退化安全；
 *  - 零开销（前置条件）：构造 / setIntensity / setTargetFormat / resize 不分配；intensity=0、show=false、
 *    history=null 时 execute 零编码（beginRenderPass=0、writeBuffer=0、不分配 buffer）；
 *  - 绘制（后置条件）：UBO 32 B / BGL 3 项 / 预乘 alpha 管线 / loadOp=load / draw(3) / UBO 8 浮点内容；
 *  - 视图身份变化重建 bind group、setTargetFormat 只重建管线；
 *  - destroy 幂等；prepare 失败置闸 + console.error（不静默吞错）；
 *  - WGSL 文本守卫：无三元、无保留字声明、uniform 全 vec4、无未解析调用、无导数内建、常量与 TS 镜像一致。
 *
 * 未覆盖（只能由主会话真机验证）：Tint/naga 编译、rgba16float 可过滤采样、实际折射观感与帧耗。
 */

// ── node 环境无 WebGPU 全局枚举：取规范真值注入 ────────────────────────────────
const STAGE_FRAGMENT = 2;
const BUF_COPY_DST = 0x08;
const BUF_UNIFORM = 0x40;
const ADDITIVE_BLEND = {
  color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
  alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
};

interface BufRec {
  label: string;
  size: number;
  usage: number;
  destroyed: boolean;
  destroy: ReturnType<typeof vi.fn>;
}
interface WriteRec {
  label: string;
  f32: Float32Array;
}
interface BglRec {
  label: string | undefined;
  entries: GPUBindGroupLayoutEntry[];
}
interface BgRec {
  label: string | undefined;
  entries: GPUBindGroupEntry[];
}
interface PassRec {
  pipeline: unknown;
  bindGroups: unknown[];
  draws: number[];
  ended: boolean;
}
interface RenderPassDesc {
  label: string;
  colorAttachments: { loadOp: GPULoadOp; storeOp: GPUTextureStoreOp; view: GPUTextureView }[];
}
interface Harness {
  ctx: Context;
  buffers: BufRec[];
  writes: WriteRec[];
  samplers: GPUSamplerDescriptor[];
  modules: string[];
  bgls: BglRec[];
  bindGroups: BgRec[];
  renderPipelines: GPURenderPipelineDescriptor[];
  renderPassDescs: RenderPassDesc[];
  passes: PassRec[];
  encoder: GPUCommandEncoder;
  beginRenderPass: ReturnType<typeof vi.fn>;
  failPipeline: boolean;
}

beforeAll(() => {
  const g = globalThis as unknown as Record<string, unknown>;
  g.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  g.GPUBufferUsage ??= {
    MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: BUF_COPY_DST, INDEX: 16, VERTEX: 32,
    UNIFORM: BUF_UNIFORM, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512,
  };
});

interface HarnessOptions {
  failPipeline?: boolean;
  preferredFormat?: GPUTextureFormat;
  width?: number;
  height?: number;
}

/** 记录型桩 device / encoder：buffer / sampler / BGL / bind group / 管线 / render pass 全部留痕。 */
function makeHarness(opts: HarnessOptions = {}): Harness {
  const h: Harness = {
    ctx: null as unknown as Context,
    buffers: [],
    writes: [],
    samplers: [],
    modules: [],
    bgls: [],
    bindGroups: [],
    renderPipelines: [],
    renderPassDescs: [],
    passes: [],
    encoder: null as unknown as GPUCommandEncoder,
    beginRenderPass: vi.fn(),
    failPipeline: opts.failPipeline === true,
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
    createSampler: (desc: GPUSamplerDescriptor): GPUSampler => {
      h.samplers.push(desc);
      return { label: desc.label } as unknown as GPUSampler;
    },
    createShaderModule: (desc: GPUShaderModuleDescriptor): GPUShaderModule => {
      h.modules.push(desc.code as string);
      return { label: desc.label } as unknown as GPUShaderModule;
    },
    createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor): GPUBindGroupLayout => {
      const rec: BglRec = { label: desc.label, entries: Array.from(desc.entries) };
      h.bgls.push(rec);
      return rec as unknown as GPUBindGroupLayout;
    },
    createPipelineLayout: (desc: GPUPipelineLayoutDescriptor): GPUPipelineLayout => {
      return { label: desc.label, getBindGroupLayout: () => Array.from(desc.bindGroupLayouts)[0] } as unknown as GPUPipelineLayout;
    },
    createRenderPipeline: (desc: GPURenderPipelineDescriptor): GPURenderPipeline => {
      if (h.failPipeline) throw new Error('fake pipeline failure');
      h.renderPipelines.push(desc);
      return { label: desc.label ?? '' } as unknown as GPURenderPipeline;
    },
    createBindGroup: (desc: GPUBindGroupDescriptor): GPUBindGroup => {
      const rec: BgRec = { label: desc.label, entries: Array.from(desc.entries) };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer: vi.fn((buffer: BufRec, _offset: number, data: BufferSource) => {
        h.writes.push({ label: buffer.label, f32: new Float32Array(data as Float32Array) });
      }),
    },
  };
  h.ctx = {
    initialized: true,
    device,
    preferredFormat: opts.preferredFormat ?? 'bgra8unorm',
    drawingBufferWidth: opts.width ?? 1280,
    drawingBufferHeight: opts.height ?? 720,
  } as unknown as Context;
  h.encoder = {
    beginRenderPass: vi.fn((desc: GPURenderPassDescriptor) => {
      h.beginRenderPass(desc);
      h.renderPassDescs.push({
        label: desc.label ?? '',
        colorAttachments: Array.from(desc.colorAttachments).map((a) => ({
          loadOp: a!.loadOp as GPULoadOp, storeOp: a!.storeOp as GPUTextureStoreOp, view: a!.view as GPUTextureView,
        })),
      });
      const rec: PassRec = { pipeline: null, bindGroups: [], draws: [], ended: false };
      h.passes.push(rec);
      return {
        setPipeline: (p: unknown) => { rec.pipeline = p; },
        setBindGroup: (_i: number, bg: unknown) => { rec.bindGroups.push(bg); },
        draw: (n: number) => { rec.draws.push(n); },
        end: () => { rec.ended = true; },
      } as unknown as GPURenderPassEncoder;
    }),
  } as unknown as GPUCommandEncoder;
  return h;
}

/** 伪纹理视图（身份即对象引用；用于触发 bind group 重建断言）。 */
function texView(label: string): GPUTextureView {
  return { label } as unknown as GPUTextureView;
}

function lastWrite(h: Harness, label: string): WriteRec {
  const list = h.writes.filter((w) => w.label === label);
  return list[list.length - 1];
}

function bindingResource(bg: BgRec, binding: number): unknown {
  return bg.entries.find((e) => e.binding === binding)?.resource;
}

// ── 1. 强度纯函数 ─────────────────────────────────────────────────────────────

describe('lensDropletIntensity：镜头雨滴强度纯函数（状态=雨强、仰角；值域不变量 + 单调性）', () => {
  it('rainIntensity = 0 恒为 0（任意仰角 / 雪强 / 缺省输入）', () => {
    for (const dot of [-1, -0.5, 0, 0.15, 0.45, 0.8, 1]) {
      for (const snow of [0, 0.4, 1]) {
        expect(lensDropletIntensity({ rainIntensity: 0, snowIntensity: snow, elevationDot: dot })).toBe(0);
      }
    }
    expect(lensDropletIntensity({ rainIntensity: 0 })).toBe(0);
    expect(lensDropletIntensity({ snowIntensity: 1, elevationDot: 1 })).toBe(0);
    expect(lensDropletIntensity(null)).toBe(0);
    expect(lensDropletIntensity(undefined)).toBe(0);
    expect(lensDropletIntensity({})).toBe(0);
  });

  it('值域恒在 [0,1]；越界 / NaN / Infinity 输入被钳制或回退', () => {
    for (const rain of [-5, -0.01, 0, 0.25, 0.5, 1, 3, NaN, Infinity, -Infinity]) {
      for (const dot of [-9, -1, -0.1, 0, 0.2, 0.45, 1, 9, NaN, Infinity]) {
        const v = lensDropletIntensity({ rainIntensity: rain, snowIntensity: 2, elevationDot: dot });
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeGreaterThanOrEqual(0);
        expect(v).toBeLessThanOrEqual(1);
      }
    }
    expect(lensDropletIntensity({ rainIntensity: 5, elevationDot: 1 })).toBe(1);
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: 99 })).toBe(1);
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: -99 })).toBe(0);
  });

  it('对 rainIntensity 单调不减（固定任意仰角）', () => {
    for (const dot of [-1, -0.1, 0, 0.1, 0.3, 0.45, 1]) {
      let prev = -1;
      for (let i = 0; i <= 20; i++) {
        const v = lensDropletIntensity({ rainIntensity: i / 20, elevationDot: dot });
        expect(v).toBeGreaterThanOrEqual(prev);
        prev = v;
      }
    }
  });

  it('对 elevationDot 单调不减 + 波 F-C 全视角区间（far/地平线/轻俯视结珠、强俯视趋 0）', () => {
    let prev = -1;
    for (let i = 0; i <= 100; i++) {
      const dot = -1 + (2 * i) / 100;
      const v = lensDropletIntensity({ rainIntensity: 1, elevationDot: dot });
      expect(v).toBeGreaterThanOrEqual(prev);
      prev = v;
    }
    const down = lensDropletIntensity({ rainIntensity: 1, elevationDot: -1 });
    const farView = lensDropletIntensity({ rainIntensity: 1, elevationDot: -0.17 });
    const strongDown = lensDropletIntensity({ rainIntensity: 1, elevationDot: -0.707 });
    const horizon = lensDropletIntensity({ rainIntensity: 1, elevationDot: 0 });
    const up30 = lensDropletIntensity({ rainIntensity: 1, elevationDot: 0.5 });
    const up90 = lensDropletIntensity({ rainIntensity: 1, elevationDot: 1 });
    expect(down).toBe(0);
    expect(farView).toBeCloseTo(0.4837, 3); // far 机位 pitch −10° ≈ dot −0.17 → ~0.48·rain
    expect(strongDown).toBeLessThan(0.05); // 强俯视 −45°（dot −0.707）趋 0
    expect(horizon).toBeGreaterThan(0);
    expect(horizon).toBeCloseTo(0.7503, 3); // 波 F-C：地平线也结珠
    expect(up30).toBeGreaterThan(horizon);
    expect(up30).toBe(1); // dot 0.5 > MAX 0.30 → 淋满
    expect(up90).toBe(1);
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: 0.6 }))
      .toBeGreaterThan(lensDropletIntensity({ rainIntensity: 1, elevationDot: 0.1 }));
  });

  it('雪系数为 0（雪不结珠）、缺省 / 非有限 elevationDot 按全暴露、常量与平滑阶跃', () => {
    expect(LENS_DROPLET_SNOW_COEFFICIENT).toBe(0);
    expect(lensDropletIntensity({ rainIntensity: 0.6, snowIntensity: 1, elevationDot: 1 }))
      .toBe(lensDropletIntensity({ rainIntensity: 0.6, snowIntensity: 0, elevationDot: 1 }));
    expect(lensDropletIntensity({ rainIntensity: 0.5 })).toBe(0.5);
    expect(lensDropletIntensity({ rainIntensity: 0.5, elevationDot: NaN })).toBe(0.5);
    expect(lensDropletIntensity({ rainIntensity: 0.5, elevationDot: Infinity })).toBe(0.5);
    const mid = (LENS_DROPLET_ELEVATION_MIN + LENS_DROPLET_ELEVATION_MAX) / 2;
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: mid })).toBeCloseTo(0.5, 12); // 阶跃中点
    expect(lensSmoothstep(0, 1, -1)).toBe(0);
    expect(lensSmoothstep(0, 1, 0)).toBe(0);
    expect(lensSmoothstep(0, 1, 0.5)).toBeCloseTo(0.5, 12);
    expect(lensSmoothstep(0, 1, 1)).toBe(1);
    expect(lensSmoothstep(0, 1, 2)).toBe(1);
  });
});

// ── 1b. 波 F-C 全视角强度映射（rain 预设各机位期望）──────────────────────────

describe('波 F-C：全视角 exposure 区间 (−0.62, 0.30) 的机位期望强度（rain×exposure）', () => {
  it('far −0.17 / 轻俯视 −0.3 / −0.5 / 仰视 +0.24 的期望值 + rain 线性缩放', () => {
    const at = (dot: number, rain = 1): number => lensDropletIntensity({ rainIntensity: rain, elevationDot: dot });
    expect(LENS_DROPLET_ELEVATION_MIN).toBe(-0.62);
    expect(LENS_DROPLET_ELEVATION_MAX).toBe(0.30);
    expect(at(-0.17)).toBeCloseTo(0.4837, 3); // far 机位 pitch −10° ≈ dot −0.17
    expect(at(-0.3)).toBeCloseTo(0.2788, 3); // 轻俯视
    expect(at(-0.5)).toBeCloseTo(0.0466, 3); // 较深俯视：趋弱
    expect(at(0.24)).toBeCloseTo(0.9878, 3); // 仰视（约 +14°）接近淋满
    expect(at(-0.17, 0.5)).toBeCloseTo(0.4837 * 0.5, 3);
    expect(at(-0.3, 0.25)).toBeCloseTo(0.2788 * 0.25, 4);
    expect(at(0.24, 0.8)).toBeCloseTo(0.9878 * 0.8, 3);
    expect(lensDropletIntensity({ rainIntensity: 0.5, elevationDot: -0.17, snowIntensity: 1 })).toBe(at(-0.17, 0.5));
  });

  it('阈值端点：≤ −0.62 → 0、≥ 0.30 → 1；强俯视 −45°（−0.707）< 0.05；区间内严格递增', () => {
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: -0.62 })).toBe(0);
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: -0.63 })).toBe(0);
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: -0.707 })).toBeLessThan(0.05);
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: 0.299 })).toBeLessThan(1);
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: 0.30 })).toBe(1);
    expect(lensDropletIntensity({ rainIntensity: 1, elevationDot: 0.9 })).toBe(1);
    let prev = -1;
    for (let i = 0; i <= 60; i++) {
      const dot = -0.62 + (0.92 * i) / 60;
      const v = lensDropletIntensity({ rainIntensity: 1, elevationDot: dot });
      expect(v).toBeGreaterThanOrEqual(prev);
      if (i > 0 && i < 60) expect(v).toBeGreaterThan(prev); // 区间内部严格递增
      prev = v;
    }
    expect(prev).toBeCloseTo(1, 12);
  });
});

describe('lensCameraElevationDot：dot(normalize(direction), normalize(position))', () => {
  it('仰视 +1 / 俯视 −1 / 水平 0（与长度无关）', () => {
    expect(lensCameraElevationDot({ x: 0, y: 0, z: 1 }, { x: 0, y: 0, z: 1 })).toBeCloseTo(1, 12);
    expect(lensCameraElevationDot({ x: 0, y: 0, z: 2 }, { x: 0, y: 0, z: 0.5 })).toBeCloseTo(1, 12);
    expect(lensCameraElevationDot({ x: 0, y: 0, z: 1 }, { x: 0, y: 0, z: -3 })).toBeCloseTo(-1, 12);
    expect(lensCameraElevationDot({ x: 0, y: 0, z: 1 }, { x: 0.7, y: 0.2, z: 0 })).toBeCloseTo(0, 12);
  });
  it('缺字段 / 零向量 / 非有限 → 回退 1（全暴露）', () => {
    expect(lensCameraElevationDot(null, { x: 0, y: 0, z: 1 })).toBe(1);
    expect(lensCameraElevationDot({ x: 0, y: 0, z: 1 }, undefined)).toBe(1);
    expect(lensCameraElevationDot({ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 1 })).toBe(1);
    expect(lensCameraElevationDot({ x: 0, y: 0, z: 1 }, { x: 0, y: 0, z: 0 })).toBe(1);
    expect(lensCameraElevationDot({ x: NaN, y: 0, z: 1 }, { x: 0, y: 0, z: 1 })).toBe(1);
    expect(lensCameraElevationDot({ x: 0, y: 0, z: 1 }, { x: Infinity, y: 0, z: 1 })).toBe(1);
  });
});

// ── 2. 水滴布局纯函数（WGSL 的 TS 镜像）──────────────────────────────────────

describe('水滴布局纯函数：哈希 / 格布局 / 圆顶法线（确定性、有界、单位法线、随强度与时间变化）', () => {
  const EPS = 1e-9;

  it('lensHash21：确定性、值域 [0,1)', () => {
    for (let i = -25; i <= 25; i++) {
      for (let j = -25; j <= 25; j += 3) {
        const x = i * 0.37 + 0.13;
        const y = j * 1.9 + 7.31;
        const a = lensHash21(x, y);
        expect(a).toBe(lensHash21(x, y));
        expect(a).toBeGreaterThanOrEqual(0);
        expect(a).toBeLessThan(1);
      }
    }
  });

  it('lensDropletCell：确定性 + 所有输出有界（中心 / 半径 / 生命周期 / 包络 / 不跨格）', () => {
    const times = [0, 0.5, 1.3, 7.7, 123.4, 1000.25];
    const intensities = [0, 0.05, 0.3, 0.6, 1];
    let presentCount = 0;
    for (const t of times) {
      for (const inten of intensities) {
        for (let cy = -6; cy < 18; cy += 3) {
          for (let cx = -4; cx < 20; cx += 2) {
            const c = lensDropletCell(cx, cy, t, inten);
            expect(c).toEqual(lensDropletCell(cx, cy, t, inten));
            expect(c.life).toBeGreaterThanOrEqual(0);
            expect(c.life).toBeLessThan(1);
            expect(c.envelope).toBeGreaterThanOrEqual(0);
            expect(c.envelope).toBeLessThanOrEqual(1);
            if (!c.present) {
              expect(c.radius).toBe(0);
              continue;
            }
            presentCount += 1;
            expect(c.envelope).toBeGreaterThan(0.001);
            expect(Math.abs(c.offsetX)).toBeLessThanOrEqual(LENS_DROPLET_BEAD_OFFSET_MAX + LENS_DROPLET_BEAD_WOBBLE + EPS);
            expect(c.offsetY).toBeGreaterThanOrEqual(-(LENS_DROPLET_BEAD_OFFSET_MAX + LENS_DROPLET_BEAD_WOBBLE) - EPS);
            expect(c.offsetY).toBeLessThanOrEqual(
              LENS_DROPLET_BEAD_OFFSET_MAX + LENS_DROPLET_BEAD_WOBBLE + LENS_DROPLET_BEAD_SLIDE_MAX + EPS);
            expect(c.radius).toBeGreaterThanOrEqual(LENS_DROPLET_BEAD_RADIUS_MIN * 0.62 * 0.74 - EPS);
            expect(c.radius).toBeLessThanOrEqual(LENS_DROPLET_BEAD_RADIUS_MAX + EPS);
            // 不变量：滴体（偏移 + 半径）整个落在本格内 → 不会跨格被裁出缺口。
            expect(Math.abs(c.offsetX) + c.radius).toBeLessThan(0.5);
            expect(Math.abs(c.offsetY) + c.radius).toBeLessThan(0.5);
          }
        }
      }
    }
    expect(presentCount).toBeGreaterThan(50);
  });

  it('占格概率与尺寸随 intensity 单调升（48×48 格统计）', () => {
    const statsAt = (inten: number): { n: number; meanRadius: number } => {
      let n = 0;
      let rSum = 0;
      for (let cy = 0; cy < 48; cy++) {
        for (let cx = 0; cx < 48; cx++) {
          const c = lensDropletCell(cx, cy, 3.25, inten);
          if (c.present) {
            n += 1;
            rSum += c.radius;
          }
        }
      }
      return { n, meanRadius: rSum / Math.max(n, 1) };
    };
    const lo = statsAt(0.05);
    const hi = statsAt(0.95);
    expect(LENS_DROPLET_BEAD_DENSITY_MAX).toBeGreaterThan(LENS_DROPLET_BEAD_DENSITY_MIN);
    expect(hi.n).toBeGreaterThan(lo.n * 1.5); // 占格概率 0.72 对 ~0.23
    expect(hi.n).toBeGreaterThan(600);
    expect(hi.meanRadius).toBeGreaterThan(lo.meanRadius);
  });

  it('随时间运动（活性）：相位 / 偏移随 timeSec 变化', () => {
    let moved = 0;
    let changedLife = 0;
    for (let cy = 0; cy < 24; cy++) {
      for (let cx = 0; cx < 24; cx++) {
        const a = lensDropletCell(cx, cy, 0, 1);
        const b = lensDropletCell(cx, cy, 2.5, 1);
        if (a.present && b.present
          && (Math.abs(a.offsetX - b.offsetX) > 1e-6 || Math.abs(a.offsetY - b.offsetY) > 1e-6)) moved += 1;
        if (Math.abs(a.life - b.life) > 0.01) changedLife += 1;
      }
    }
    expect(changedLife).toBeGreaterThan(100);
    expect(moved).toBeGreaterThan(10);
  });

  it('lensDomeNormal：穹顶内单位长、中心朝上、边缘 nz 更小、穹顶外为零向量', () => {
    expect(lensDomeNormal(0, 0)).toEqual([0, 0, 1]);
    for (let i = 0; i < 40; i++) {
      const a = (i / 40) * Math.PI * 2;
      for (const r of [0.1, 0.35, 0.7, 0.95, 0.999]) {
        const [nx, ny, nz] = lensDomeNormal(Math.cos(a) * r, Math.sin(a) * r);
        expect(Math.hypot(nx, ny, nz)).toBeCloseTo(1, 9);
        expect(nz).toBeGreaterThan(0);
        expect(nx).toBeCloseTo(Math.cos(a) * r * LENS_DROPLET_DOME_SLOPE, 12);
        expect(ny).toBeCloseTo(Math.sin(a) * r * LENS_DROPLET_DOME_SLOPE, 12);
      }
    }
    const nzEdge = lensDomeNormal(0.999, 0)[2];
    expect(nzEdge).toBeLessThan(0.6);
    expect(nzEdge).toBeLessThan(lensDomeNormal(0, 0)[2]);
    expect(lensDomeNormal(1, 0)).toEqual([0, 0, 0]);
    expect(lensDomeNormal(0.8, 0.8)).toEqual([0, 0, 0]);
    expect(lensDomeNormal(NaN, 0)).toEqual([0, 0, 0]);
  });
});

// ── 3. WGSL 文本守卫（与 tests/shaders/wgslLetReassign.spec.ts 同口径的本地子集）──

function stripWgslComments(wgsl: string): string {
  return wgsl
    .split('\n')
    .map((l) => l.replace(/\/\/.*$/, ''))
    .join('\n')
    .replace(/\/\*[\s\S]*?\*\//g, '');
}

/** WGSL 规范保留关键字（声明位命中即解析期报错）。 */
const WGSL_RESERVED = new Set([
  'NULL', 'Self', 'abstract', 'active', 'alignas', 'alignof', 'as', 'asm', 'asm_fragment',
  'async', 'attribute', 'auto', 'await', 'become', 'binding_array', 'cast', 'catch', 'class',
  'co_await', 'co_return', 'co_yield', 'coherent', 'column_major', 'common', 'compile',
  'compile_fragment', 'concept', 'const_cast', 'consteval', 'constexpr', 'constinit', 'crate',
  'debugger', 'decltype', 'delete', 'demote', 'demote_to_helper', 'do', 'dynamic_cast',
  'enum', 'explicit', 'export', 'extends', 'extern', 'external', 'fallthrough', 'filter',
  'final', 'finally', 'friend', 'from', 'fxGroup', 'get', 'goto', 'groupshared', 'highp',
  'impl', 'implements', 'import', 'inline', 'instanceof', 'interface', 'layout', 'lowp',
  'macro', 'macro_rules', 'match', 'mediump', 'meta', 'mod', 'module', 'move', 'mut',
  'mutable', 'namespace', 'new', 'nil', 'noexcept', 'noinline', 'nointerpolation',
  'non_coherent', 'noncoherent', 'noperspective', 'null', 'nullptr', 'of', 'operator',
  'package', 'packoffset', 'partition', 'pass', 'patch', 'pixelfragment', 'precise',
  'precision', 'premerge', 'priv', 'protected', 'pub', 'public', 'readonly', 'ref',
  'regardless', 'register', 'reinterpret_cast', 'require', 'resource', 'restrict', 'self',
  'set', 'shared', 'sizeof', 'smooth', 'snorm', 'static', 'static_assert', 'static_cast',
  'std', 'subroutine', 'super', 'target', 'template', 'this', 'thread_local', 'throw',
  'trait', 'try', 'type', 'typedef', 'typeid', 'typename', 'typeof', 'union', 'unless',
  'unorm', 'unsafe', 'unsized', 'use', 'using', 'varying', 'virtual', 'volatile', 'wgsl',
  'where', 'while', 'writeonly', 'yield',
]);

/** 声明位保留字扫描（let/var/const/fn/struct 后的标识符）。 */
function scanReservedDecls(wgsl: string): string[] {
  const hits: string[] = [];
  for (const m of stripWgslComments(wgsl).matchAll(/\b(?:let|var|const|fn|struct)\s+([a-zA-Z_]\w*)/g)) {
    if (WGSL_RESERVED.has(m[1])) hits.push(m[1]);
  }
  return hits;
}

const WGSL_BUILTINS = new Set([
  'vec2', 'vec3', 'vec4', 'vec2f', 'vec3f', 'vec4f', 'mat2x2', 'mat3x3', 'mat4x4', 'f32', 'u32', 'i32', 'bool', 'array',
  'dot', 'cross', 'distance', 'length', 'normalize', 'reflect', 'refract', 'abs', 'sign', 'clamp', 'saturate',
  'min', 'max', 'mix', 'step', 'smoothstep', 'fma', 'floor', 'ceil', 'round', 'trunc', 'fract', 'modf', 'pow',
  'exp', 'exp2', 'log', 'log2', 'sqrt', 'inverseSqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
  'select', 'textureSampleLevel', 'textureSample', 'textureLoad', 'textureDimensions', 'textureGather',
  'dpdx', 'dpdy', 'fwidth', 'bitcast', 'all', 'any',
]);

/** 调用了但未定义且非 builtin 的标识符（拼错 / 漏拼守卫）。 */
function scanUnresolvedCalls(wgsl: string): string[] {
  const cleaned = stripWgslComments(wgsl);
  const defined = new Set<string>();
  for (const m of cleaned.matchAll(/\bfn\s+([a-zA-Z_]\w*)\s*[<(]/g)) defined.add(m[1]);
  const skip = new Set(['if', 'for', 'while', 'switch', 'return', 'discard', 'let', 'var', 'const', 'fn', 'struct', 'loop', 'break', 'continue', 'else']);
  const unresolved = new Set<string>();
  for (const m of cleaned.matchAll(/(?<![.\w@$])([a-zA-Z_]\w*)\s*\(/g)) {
    const name = m[1];
    if (!skip.has(name) && !defined.has(name) && !WGSL_BUILTINS.has(name)) unresolved.add(name);
  }
  return [...unresolved];
}

describe('LensDropletsShader WGSL 文本守卫', () => {
  const wgsl = LENS_DROPLETS_SHADER;
  const body = wgsl.slice(FULLSCREEN_VS.length); // 本文件自有段（不含 FULLSCREEN_VS 的 VSOut / vs_main）
  const clean = stripWgslComments(body);

  it('拼接 FULLSCREEN_VS；3 个绑定（uniform / 可过滤 float 纹理 / filtering 采样器）与入口齐全', () => {
    expect(wgsl.startsWith(FULLSCREEN_VS)).toBe(true);
    expect(body).toContain('@group(0) @binding(0) var<uniform> u : LensDropletsUniforms;');
    expect(body).toContain('@group(0) @binding(1) var srcTex : texture_2d<f32>;');
    expect(body).toContain('@group(0) @binding(2) var srcSmp : sampler;');
    expect(body).toContain('@fragment\nfn fs_main(in : VSOut) -> @location(0) vec4<f32>');
    expect(body).not.toContain('@binding(3)');
  });

  it('uniform 结构体只含 vec4<f32> 成员，大小 = 8 floats = 32 B（两种 vec2 对齐规则下同布局）', () => {
    const m = /struct LensDropletsUniforms \{([\s\S]*?)\}/.exec(body);
    expect(m).not.toBeNull();
    const members = stripWgslComments(m![1]).split(',').map((s) => s.trim()).filter((s) => s.length > 0);
    expect(members).toHaveLength(2);
    for (const member of members) expect(member).toMatch(/^[a-zA-Z_]\w*\s*:\s*vec4<f32>$/);
    expect(members.map((s) => s.split(':')[0].trim())).toEqual(['params', 'viewport']);
    expect(LENS_DROPLETS_UNIFORM_FLOATS).toBe(8);
    expect(LENS_DROPLETS_UNIFORM_BYTES).toBe(32);
    expect(body).not.toMatch(/array<\s*vec4<f32>\s*>/); // 无 uniform 数组
  });

  it('同时读 u.params 与 u.viewport 的已写槽；UBO 仅 8 浮点（TS 侧写入偏移一致）', () => {
    for (const member of ['u.params.x', 'u.params.y', 'u.params.z', 'u.params.w', 'u.viewport.y', 'u.viewport.z']) {
      expect(clean).toContain(member);
    }
    expect(clean).toContain('clamp(u.params.x, 0.0, 1.0)');
    expect(clean).toContain('refrPx = u.params.w * resScale * (0.55 + 0.45 * inten)');
    expect(clean).toContain('resScale = hPx / 1080.0');
  });

  it('无三元运算符（WGSL 无 ?:）、无保留字声明、无 let 重赋值', () => {
    expect(clean).not.toContain('?');
    expect(scanReservedDecls(body)).toEqual([]);
    // 自检：守卫能抓到历史坏模式
    expect(scanReservedDecls('let target = 1.0;')).toEqual(['target']);
    expect(scanReservedDecls('let ref = 1.0;')).toEqual(['ref']);
    expect(scanReservedDecls('let active = 1.0;')).toEqual(['active']);
    expect(scanReservedDecls('var dome : LensDome;')).toEqual([]);
    const hits: string[] = [];
    for (const block of clean.split(/(?=^(?:@\w+\s*\n)?fn\s)/m)) {
      const lines = block.split('\n');
      const names = new Map<string, number>();
      lines.forEach((line, i) => {
        const decl = line.match(/^\s*let\s+([a-zA-Z_]\w*)\s*(?::[^=]+)?=/);
        if (decl) names.set(decl[1], i);
      });
      names.forEach((declIdx, name) => {
        for (let j = declIdx + 1; j < Math.min(declIdx + 30, lines.length); j++) {
          if (new RegExp(`^\\s*${name}\\s*(?:\\+=|-=|\\*=|/=|%=)?=(?!=)`).test(lines[j])) {
            hits.push(`${name}@${j + 1}`);
            break;
          }
        }
      });
    }
    expect(hits).toEqual([]);
  });

  it('无未解析 fn 调用（内置白名单 + 本段定义）、无导数内建、仅显式 LOD 采样、discard 仅作早退', () => {
    expect(scanUnresolvedCalls(body)).toEqual([]);
    expect(scanUnresolvedCalls('fn a() { return nope(1.0); }')).toEqual(['nope']);
    expect(clean).not.toMatch(/\b(?:dpdx|dpdy|fwidth|dpdxCoarse|dpdyCoarse)\s*\(/);
    expect(clean).not.toMatch(/textureSample\s*\(/); // 必须 textureSampleLevel(..., 0.0)
    expect((clean.match(/textureSampleLevel\(srcTex, srcSmp, /g) ?? []).length).toBe(6); // base 3 + 色散 R/G/B 3
    expect(clean).not.toMatch(/textureSampleGrad|textureSampleBias/);
    expect((clean.match(/\bdiscard;/g) ?? []).length).toBe(2); // intensity 早退 + 无滴早退
  });

  it('TS 镜像常量与 WGSL const 字面值一致（改一边必须同步另一边）', () => {
    const table: ReadonlyArray<readonly [string, number, string]> = [
      ['LENS_GRID_CELLS', LENS_DROPLET_GRID_CELLS, '12.0'],
      ['LENS_BEAD_RMIN', LENS_DROPLET_BEAD_RADIUS_MIN, '0.09'],
      ['LENS_BEAD_RMAX', LENS_DROPLET_BEAD_RADIUS_MAX, '0.30'],
      ['LENS_BEAD_OFFSET', LENS_DROPLET_BEAD_OFFSET_MAX, '0.09'],
      ['LENS_BEAD_WOBBLE', LENS_DROPLET_BEAD_WOBBLE, '0.02'],
      ['LENS_BEAD_SLIDE', LENS_DROPLET_BEAD_SLIDE_MAX, '0.08'],
      ['LENS_BEAD_DENS_LO', LENS_DROPLET_BEAD_DENSITY_MIN, '0.20'],
      ['LENS_BEAD_DENS_HI', LENS_DROPLET_BEAD_DENSITY_MAX, '0.80'],
      ['LENS_BLUR_PX', LENS_DROPLET_BLUR_PX, '2.2'],
      ['LENS_DISPERSION_PX', LENS_DROPLET_DISPERSION_PX, '0.35'],
      ['LENS_REFR_GAIN', LENS_DROPLET_REFR_GAIN, '1.55'],
      ['LENS_GRAD_BASE', LENS_DROPLET_GRAD_BASE, '1.10'],
      ['LENS_GRAD_NY', LENS_DROPLET_GRAD_NY, '0.08'],
      ['LENS_DARK_CLAMP', LENS_DROPLET_DARK_CLAMP, '0.30'],
      ['LENS_CORE_SOFT', LENS_DROPLET_CORE_SOFT, '0.55'],
      ['LENS_SPEC_POW', LENS_DROPLET_SPEC_POW, '28.0'],
      ['LENS_SPEC_GAIN', LENS_DROPLET_SPEC_GAIN, '0.8'],
      ['LENS_SPEC2_POW', LENS_DROPLET_SPEC2_POW, '42.0'],
      ['LENS_SPEC2_GAIN', LENS_DROPLET_SPEC2_GAIN, '0.32'],
      ['LENS_RIM_POW', LENS_DROPLET_RIM_POW, '2.2'],
      ['LENS_FRESNEL_GAIN', LENS_DROPLET_FRESNEL_GAIN, '0.85'],
      ['LENS_ZOOM_PULL', LENS_DROPLET_ZOOM_PULL, '2.0'],
      ['LENS_REFR_MAX_PX', LENS_DROPLET_REFR_MAX_PX, '12.0'],
      ['LENS_STREAK_COLS', LENS_DROPLET_STREAK_COLS, '10.0'],
      ['LENS_STREAK_ROWS', LENS_DROPLET_STREAK_ROWS, '3.5'],
      ['LENS_STREAK_RMIN', LENS_DROPLET_STREAK_RADIUS_MIN, '0.004'],
      ['LENS_STREAK_RMAX', LENS_DROPLET_STREAK_RADIUS_MAX, '0.0075'],
      ['LENS_STREAK_DENS_LO', LENS_DROPLET_STREAK_DENSITY_MIN, '0.08'],
      ['LENS_STREAK_DENS_HI', LENS_DROPLET_STREAK_DENSITY_MAX, '0.55'],
      ['LENS_STREAK_TAIL_GAP', LENS_DROPLET_STREAK_TAIL_GAP, '2.2'],
      ['LENS_STREAK_TAIL_RX1', LENS_DROPLET_STREAK_TAIL_RX1, '0.55'],
      ['LENS_STREAK_TAIL_RX2', LENS_DROPLET_STREAK_TAIL_RX2, '0.38'],
      ['LENS_STREAK_TAIL_ELONG', LENS_DROPLET_STREAK_TAIL_ELONG, '1.25'],
      ['LENS_STREAK_TAIL_GATE1', LENS_DROPLET_STREAK_TAIL_GATE1, '0.35'],
      ['LENS_STREAK_TAIL_GATE2', LENS_DROPLET_STREAK_TAIL_GATE2, '0.65'],
      ['LENS_DOME_SLOPE', LENS_DROPLET_DOME_SLOPE, '0.92'],
    ];
    for (const [name, tsValue, literal] of table) {
      expect(Number(literal)).toBe(tsValue);
      expect(clean).toContain(`const ${name} : f32 = ${literal};`);
    }
    expect(LENS_DROPLET_REFRACTION_PX).toBe(13);
    // 珠滴法线与 TS 镜像同式：q = (f - off) / rad; nx = q.x * slope; nz = sqrt(1 - nx² - ny²)
    expect(clean).toContain('dome.nx = q.x * LENS_DOME_SLOPE;');
    expect(clean).toContain('dome.ny = q.y * LENS_DOME_SLOPE;');
    expect(clean).toContain('dome.nz = sqrt(max(1.0 - (dome.nx * dome.nx + dome.ny * dome.ny), 0.0));');
  });

  it('渲染语义守卫：凸透镜反向折射（zoom/offset）、纯加色 delta 输出（alpha=0）、珠滴 + 流痕双层、流痕随时间下移', () => {
    expect(clean).toContain('let refrUvG = clamp(zoomUv - offClamped,');
    expect(clean).toContain('return vec4<f32>(deltaRefr + hl, 0.0);');
    expect(clean).toContain('let bead = lensBeads(p, t, inten);');
    expect(clean).toContain('let streak = lensStreaks(p, t, inten, clamp(u.viewport.z, 0.0, 1.0));');
    // 流痕向下移动：qy 里 t 的系数为负（−t × speed）→ 特征 y 随 t 增大而增大（屏幕向下）。
    expect(clean).toContain('let qy = p.y * LENS_STREAK_ROWS - t * speed + r3;');
    expect(clean).toContain('var d = fy - 0.86;');
  });

  it('波 F-C 观感守卫：色散三通道、同域差值 deltaRefr、rim/spec、尾珠串（去蝌蚪拖尾）', () => {
    // 色散：R/B 沿折射方向反向偏移，G 直通 → vec3(colR.r, colG.g, colB.b)
    expect(clean).toContain('let dispPx = LENS_DISPERSION_PX * resScale;');
    expect(clean).toContain('let refrUvR = clamp(refrUvG - dispUv,');
    expect(clean).toContain('let refrUvG = clamp(zoomUv - offClamped,');
    expect(clean).toContain('let refrUvB = clamp(refrUvG + dispUv,');
    expect(clean).toContain('let refr = vec3<f32>(colR.r, colG.g, colB.b);');
    expect(clean).toContain('let deltaRaw = refr * (LENS_REFR_GAIN * grad) - base;');
    // 通透（R4 同域差值叠加）：不再滴内压暗、不再整块替换；delta 乘 lensW×cov 纯加色叠在 dst 上
    expect(clean).not.toContain('shade');
    expect(clean).toContain('let lensW = smoothstep(0.0, LENS_CORE_SOFT, nz);');
    expect(clean).toContain('let deltaRefr = deltaClamped * (lensW * cov);');
    // 边缘 Fresnel 亮环 + 偏上小高光点
    expect(clean).toContain('let spec = pow(max(dot(refl, lightDir), 0.0), LENS_SPEC_POW) * LENS_SPEC_GAIN;');
    expect(clean).toContain('let spec2 = pow(max(dot(refl, lightDir2), 0.0), LENS_SPEC2_POW) * LENS_SPEC2_GAIN;');
    expect(clean).toContain('let rimRaw = pow(1.0 - nz, LENS_RIM_POW);');
    expect(clean).toContain('let rim = rimRaw * LENS_FRESNEL_GAIN;');
    expect(clean).toContain('reflect(vec3<f32>(0.0, 0.0, -1.0), n3)');
    // 去蝌蚪拖尾：旧连续长尾常量 / 蛇形摆动移除，改为 ≤2 颗椭圆短泪珠（纵径 = ELONG × 横径）+ 按列哈希随机缺席
    expect(clean).not.toContain('LENS_STREAK_LEN_MIN');
    expect(clean).not.toContain('LENS_STREAK_LEN_MAX');
    expect(clean).not.toContain('let wig = sin(s * 5.5');
    expect(clean).toContain('let ry1 = rx1 * LENS_STREAK_TAIL_ELONG;');
    expect(clean).toContain('let ry2 = rx2 * LENS_STREAK_TAIL_ELONG;');
    expect(clean).toContain('if (d < 0.0 && r4 > LENS_STREAK_TAIL_GATE1) {');
    expect(clean).toContain('if (d < 0.0 && r4 > LENS_STREAK_TAIL_GATE2) {');
    // 尾珠串总长上限：头半径 + 2×间距 + 第 2 颗尾珠纵半轴 = rHead×(1 + 2×GAP + RX2×ELONG) ≈ 5.875×rHead
    const tailSpan = 1 + 2 * LENS_DROPLET_STREAK_TAIL_GAP + LENS_DROPLET_STREAK_TAIL_RX2 * LENS_DROPLET_STREAK_TAIL_ELONG;
    expect(tailSpan).toBeCloseTo(5.875, 6);
    expect(LENS_DROPLET_STREAK_RADIUS_MAX * tailSpan).toBeLessThan(0.05); // < 0.05 屏高（旧连续长尾上限 0.13）
    // 色散 ±0.25–0.4 px @1080p（R2 收窄，避免彩色毛边）；亮度补偿 > 1
    expect(LENS_DROPLET_DISPERSION_PX).toBeGreaterThanOrEqual(0.25);
    expect(LENS_DROPLET_DISPERSION_PX).toBeLessThanOrEqual(0.4);
    expect(LENS_DROPLET_REFR_GAIN).toBeGreaterThan(1);
  });

  it('波 F-C R4 同域差值守卫：纯加色 delta + DARK_CLAMP 钳位 + 净提亮 GAIN>1 + 鱼眼缩小采样 K>1 + 折射偏移上限 + 亮环/高光', () => {
    // 纯加色（dst 保底）：alpha 输出 0、无替换项（旧 lifted/col×alpha/addRefr 全移除）
    expect(clean).toContain('return vec4<f32>(deltaRefr + hl, 0.0);');
    expect(clean).not.toContain('lifted');
    expect(clean).not.toContain('LENS_CORE_ALPHA');
    expect(clean).not.toContain('LENS_CENTER_GAIN');
    expect(clean).not.toContain('LENS_ENV_REL');
    expect(clean).not.toContain('LENS_ENV_LIFT');
    expect(clean).not.toContain('addRefr');
    expect(clean).not.toContain('LENS_REFR_ADD');
    expect(clean).not.toContain('LENS_CHROMA_GAIN');
    // 同域差值：delta = refr×(REFR_GAIN×grad) − base，每通道钳 ≥ −base×DARK_CLAMP，再乘 lensW×cov
    expect(clean).toContain('let grad = LENS_GRAD_BASE + ny * LENS_GRAD_NY;');
    expect(clean).toContain('let deltaRaw = refr * (LENS_REFR_GAIN * grad) - base;');
    expect(clean).toContain('let deltaFloor = -base * LENS_DARK_CLAMP;');
    expect(clean).toContain('let deltaClamped = max(deltaRaw, deltaFloor);');
    expect(clean).toContain('let deltaRefr = deltaClamped * (lensW * cov);');
    // 中心权重软边：lensW = smoothstep(0, LENS_CORE_SOFT 0.55, nz)（滴内主体全权重 → 存在感够；外缘靠 cov AA 归零）
    expect(clean).toContain('let lensW = smoothstep(0.0, LENS_CORE_SOFT, nz);');
    expect(clean).not.toContain('nz * nz');
    expect(LENS_DROPLET_CORE_SOFT).toBeGreaterThan(0.4);
    expect(LENS_DROPLET_CORE_SOFT).toBeLessThan(0.7);
    // 净提亮：REFR_GAIN > 1（推演：src 约 dst 的 0.6、需 +8 灰阶 → (GAIN×grad−1)≈0.45–0.62 → GAIN 1.4–1.6）
    expect(LENS_DROPLET_REFR_GAIN).toBeGreaterThan(1);
    expect(LENS_DROPLET_REFR_GAIN).toBeGreaterThanOrEqual(1.35);
    expect(LENS_DROPLET_REFR_GAIN).toBeLessThanOrEqual(1.65);
    // 内部梯度：下缘更亮（ny>0）/上缘略收；基准 ≥1 保证上缘也净提亮
    expect(LENS_DROPLET_GRAD_BASE).toBeGreaterThanOrEqual(1.0);
    expect(LENS_DROPLET_GRAD_NY).toBeGreaterThan(0);
    expect(LENS_DROPLET_GRAD_BASE - LENS_DROPLET_GRAD_NY * LENS_DROPLET_DOME_SLOPE).toBeGreaterThan(0.9);
    expect(LENS_DROPLET_GRAD_BASE + LENS_DROPLET_GRAD_NY * LENS_DROPLET_DOME_SLOPE).toBeGreaterThan(LENS_DROPLET_GRAD_BASE);
    // 负 delta 钳位（防暗斑）：0 < DARK_CLAMP ≤ 0.40（最大扣减 ≤ 40% src 值，且叠在 dst 之上而非替换）
    expect(LENS_DROPLET_DARK_CLAMP).toBeGreaterThan(0);
    expect(LENS_DROPLET_DARK_CLAMP).toBeLessThanOrEqual(0.4);
    // 鱼眼缩小采样 K>1（R3）：zoomUv = centerUv + rel×K，把周围一大圈背景压缩进珠内（K ∈ [1.8, 2.4]）
    expect(clean).toContain('let zoomUv = centerUv + rel * LENS_ZOOM_PULL;');
    expect(LENS_DROPLET_ZOOM_PULL).toBeGreaterThanOrEqual(1.8);
    expect(LENS_DROPLET_ZOOM_PULL).toBeLessThanOrEqual(2.4);
    expect(LENS_DROPLET_REFRACTION_PX * LENS_DROPLET_DOME_SLOPE).toBeLessThanOrEqual(LENS_DROPLET_REFR_MAX_PX);
    expect(clean).toContain('let offClamped = select(offRaw, offRaw * (maxOffPx / max(offPx, 1e-5)), offPx > maxOffPx);');
    // 高光柔化：主光 pow ≤ 32、增益 ≤ 1；二次反射点更弱更小（右下）
    expect(LENS_DROPLET_SPEC_POW).toBeLessThanOrEqual(32);
    expect(LENS_DROPLET_SPEC_GAIN).toBeLessThanOrEqual(1);
    expect(LENS_DROPLET_SPEC2_POW).toBeGreaterThan(LENS_DROPLET_SPEC_POW);
    expect(LENS_DROPLET_SPEC2_GAIN).toBeLessThan(LENS_DROPLET_SPEC_GAIN);
    expect(clean).toContain('let lightDir = normalize(vec3<f32>(-0.28, -0.55, 0.80));');
    expect(clean).toContain('let lightDir2 = normalize(vec3<f32>(0.42, 0.30, 0.86));');
    // 珠滴 / 流痕滴水中心（供放大映射的 centerUv）
    expect(clean).toContain('dome.cx = (id.x + 0.5 + off.x) / LENS_GRID_CELLS;');
    expect(clean).toContain('dome.cy = (id.y + 0.5 + off.y) / LENS_GRID_CELLS;');
    expect(clean).toContain('var bestCx = (ix + 0.5 + xoff) / LENS_STREAK_COLS;');
    expect(clean).toContain('let headPy = (qy - d + t * speed - r3) / LENS_STREAK_ROWS;');
    expect(clean).toContain('dome.cx = bestCx;');
    expect(clean).toContain('dome.cy = bestCy;');
    // 亮环稍粗更亮（R3）：pow 2.2 × 0.85，环位于珠半径外侧约 20%
    expect(LENS_DROPLET_RIM_POW).toBeLessThanOrEqual(2.2);
    expect(LENS_DROPLET_FRESNEL_GAIN).toBeGreaterThanOrEqual(0.8);
    expect(clean).toContain('let rimRaw = pow(1.0 - nz, LENS_RIM_POW);');
    expect(clean).toContain('let rim = rimRaw * LENS_FRESNEL_GAIN;');
    // 尺寸 / 密度（R3）：半径 0.09–0.30 格、sqrt(h3) 偏中大珠、密度上限 0.80、偏移+抖动+下滑+半径仍 < 0.5 格（不跨格）
    expect(LENS_DROPLET_BEAD_RADIUS_MIN).toBe(0.09);
    expect(LENS_DROPLET_BEAD_RADIUS_MAX).toBe(0.3);
    expect(LENS_DROPLET_BEAD_DENSITY_MAX).toBe(0.8);
    expect(clean).toContain('let rad = mix(LENS_BEAD_RMIN, LENS_BEAD_RMAX, sqrt(h3)) * size * (0.74 + 0.26 * env);');
    expect(LENS_DROPLET_BEAD_OFFSET_MAX + LENS_DROPLET_BEAD_WOBBLE + LENS_DROPLET_BEAD_SLIDE_MAX + LENS_DROPLET_BEAD_RADIUS_MAX)
      .toBeLessThan(0.5);
  });
});

// ── 4. 类协议与晴天零开销（记录型桩 device）──────────────────────────────────

describe('LensDroplets：接口形状 / 缺省值（无 GPU 环境构造不抛）', () => {
  it('implements IPass 形状：label / show / taaLayer / prepare / execute / updateCamera / resize / destroy / setTargetFormat / setSourceHistory', () => {
    const fx = new LensDroplets(null);
    expect(fx.label).toBe('LensDroplets');
    expect(fx.show).toBe(true);
    expect(fx.taaLayer).toBe('post');
    expect(fx.intensity).toBe(0);
    expect(fx.timeOverride).toBeNull();
    for (const m of [
      'prepare', 'execute', 'updateCamera', 'resize', 'destroy', 'setTargetFormat',
      'setSourceHistory', 'bindSceneHistory', 'setIntensity', 'setWeatherInfluence', 'setTimeOverride',
    ]) {
      expect(typeof (fx as unknown as Record<string, unknown>)[m]).toBe('function');
    }
  });

  it('null context 下 prepare / execute / resize / setTargetFormat / updateCamera / destroy 安全不抛；destroy 幂等', () => {
    const fx = new LensDroplets(null, { intensity: 1 });
    expect(() => fx.prepare()).not.toThrow();
    expect(() => fx.resize(1280, 720)).not.toThrow();
    expect(() => fx.setTargetFormat('rgba16float')).not.toThrow();
    expect(() => fx.execute({} as GPUCommandEncoder, texView('T'), 0)).not.toThrow();
    expect(() => fx.updateCamera({})).not.toThrow();
    expect(() => fx.destroy()).not.toThrow();
    expect(() => fx.destroy()).not.toThrow();
  });

  it('选项与 setIntensity 钳制：intensity [0,1] 非有限→0；refractionPx 默认 8', () => {
    const fx = new LensDroplets(null);
    fx.setIntensity(2); expect(fx.intensity).toBe(1);
    fx.setIntensity(-3); expect(fx.intensity).toBe(0);
    fx.setIntensity(NaN); expect(fx.intensity).toBe(0);
    fx.setIntensity(Infinity); expect(fx.intensity).toBe(0);
    fx.setIntensity(0.37); expect(fx.intensity).toBe(0.37);
    expect(new LensDroplets(null, { intensity: 9 }).intensity).toBe(1);
    expect(new LensDroplets(null, { intensity: NaN }).intensity).toBe(0);
    expect(LENS_DROPLET_REFRACTION_PX).toBe(13);
  });
});

describe('晴天零开销：未喂强度 / show=false 时 execute 零编码、零分配、不取源', () => {
  it('构造 / setIntensity / setTargetFormat / resize / updateCamera 不分配任何 GPU 资源', () => {
    const h = makeHarness();
    const fx = new LensDroplets(h.ctx);
    fx.setIntensity(0.8);
    fx.setTargetFormat('rgba16float');
    fx.resize(1920, 1080);
    fx.updateCamera({ position: { x: 0, y: 0, z: 1 }, direction: { x: 0, y: 0, z: 1 } });
    fx.setSourceHistory(() => texView('history'));
    expect(h.buffers).toHaveLength(0);
    expect(h.samplers).toHaveLength(0);
    expect(h.bgls).toHaveLength(0);
    expect(h.bindGroups).toHaveLength(0);
    expect(h.renderPipelines).toHaveLength(0);
    expect(h.modules).toHaveLength(0);
    expect(h.writes).toHaveLength(0);
    expect(h.beginRenderPass).not.toHaveBeenCalled();
  });

  it('intensity = 0（缺省）：execute 首行早退——不调用 getter、不 prepare、不写 UBO、不碰 encoder', () => {
    const h = makeHarness();
    const fx = new LensDroplets(h.ctx);
    const getter = vi.fn(() => texView('history'));
    fx.setSourceHistory(getter);
    fx.execute(h.encoder, texView('T'), 3.5);
    expect(getter).not.toHaveBeenCalled();
    expect(h.beginRenderPass).not.toHaveBeenCalled();
    expect(h.writes).toHaveLength(0);
    for (const list of [h.buffers, h.samplers, h.bgls, h.bindGroups, h.renderPipelines, h.modules]) {
      expect(list).toHaveLength(0);
    }
  });

  it('show = false：即使强度 > 0 也零编码（直接调用时的兜底；EffectManager 已跳过）', () => {
    const h = makeHarness();
    const fx = new LensDroplets(h.ctx);
    fx.setIntensity(1);
    fx.show = false;
    const getter = vi.fn(() => texView('history'));
    fx.setSourceHistory(getter);
    fx.execute(h.encoder, texView('T'), 1);
    expect(getter).not.toHaveBeenCalled();
    expect(h.beginRenderPass).not.toHaveBeenCalled();
    expect(h.writes).toHaveLength(0);
    expect(h.buffers).toHaveLength(0);
  });

  it('history getter 返回 null（后处理关 / 未就绪）：零编码零分配；就绪后才 prepare；解绑后再次零编码', () => {
    const h = makeHarness();
    const fx = new LensDroplets(h.ctx);
    fx.setIntensity(0.5);
    let source: GPUTextureView | null = null;
    const getter = vi.fn(() => source);
    fx.bindSceneHistory(getter); // 别名同 setSourceHistory
    fx.execute(h.encoder, texView('T'), 1);
    expect(getter).toHaveBeenCalledTimes(1);
    expect(h.beginRenderPass).not.toHaveBeenCalled();
    expect(h.writes).toHaveLength(0);
    expect(h.buffers).toHaveLength(0);
    expect(h.renderPipelines).toHaveLength(0);
    // 就绪：开始分配并绘制
    source = texView('history');
    fx.execute(h.encoder, texView('T'), 1);
    expect(h.buffers).toHaveLength(1);
    expect(h.beginRenderPass).toHaveBeenCalledTimes(1);
    expect(h.writes).toHaveLength(1);
    // setSourceHistory(null) → 关闭：再次零编码
    fx.setSourceHistory(null);
    fx.execute(h.encoder, texView('T'), 2);
    expect(h.beginRenderPass).toHaveBeenCalledTimes(1);
    expect(h.writes).toHaveLength(1);
  });
});

// ── 5. GPU 资源规格与绘制 ────────────────────────────────────────────────────

describe('LensDroplets 绘制：资源规格 / 管线状态 / render pass（记录型桩 device）', () => {
  it('首次有效 execute 懒建：UBO 32 B、线性 clamp 采样器、BGL 3 项、预乘 alpha 管线、单次 draw(3) loadOp=load', () => {
    const h = makeHarness(); // preferredFormat bgra8unorm，1280×720
    const fx = new LensDroplets(h.ctx, { intensity: 0.8 });
    const srcA = texView('history-A');
    fx.setSourceHistory(() => srcA);
    const target = texView('target');
    fx.execute(h.encoder, target, 3.5);

    // UBO
    expect(h.buffers).toHaveLength(1);
    const ubo = h.buffers[0];
    expect(ubo.label).toBe('LensDroplets.UBO');
    expect(ubo.size).toBe(32);
    expect(ubo.size).toBe(LENS_DROPLETS_UNIFORM_BYTES);
    expect(ubo.usage).toBe(BUF_UNIFORM | BUF_COPY_DST);

    // 采样器：可过滤 float（rgba16float）→ 线性过滤 + clamp-to-edge
    expect(h.samplers).toHaveLength(1);
    expect(h.samplers[0]).toMatchObject({
      label: 'LensDroplets.LinearSampler',
      minFilter: 'linear', magFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });

    // BGL：3 项
    expect(h.bgls).toHaveLength(1);
    const bgl = h.bgls[0];
    expect(bgl.label).toBe('LensDroplets.BGL');
    expect(bgl.entries).toHaveLength(3);
    expect(bgl.entries[0]).toMatchObject({ binding: 0, visibility: STAGE_FRAGMENT, buffer: { type: 'uniform' } });
    expect(bgl.entries[1]).toMatchObject({ binding: 1, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } });
    expect(bgl.entries[2]).toMatchObject({ binding: 2, visibility: STAGE_FRAGMENT, sampler: { type: 'filtering' } });

    // bind group：0=UBO，1=history 视图，2=采样器
    expect(h.bindGroups).toHaveLength(1);
    const bg = h.bindGroups[0];
    expect(bg.label).toBe('LensDroplets.BG');
    expect((bindingResource(bg, 0) as { buffer: unknown }).buffer).toBe(ubo);
    expect(bindingResource(bg, 1)).toBe(srcA);
    expect(bindingResource(bg, 2)).toMatchObject({ label: 'LensDroplets.LinearSampler' });

    // 管线
    expect(h.renderPipelines).toHaveLength(1);
    const pipe = h.renderPipelines[0];
    expect(pipe.label).toBe('LensDroplets.Pipeline');
    expect(pipe.primitive?.topology).toBe('triangle-list');
    expect((pipe.vertex as GPUVertexState).entryPoint).toBe('vs_main');
    const frag = pipe.fragment as GPUFragmentState;
    expect(frag.entryPoint).toBe('fs_main');
    expect(frag.targets).toHaveLength(1);
    expect(frag.targets[0]!.format).toBe('bgra8unorm'); // 构造缺省 = context.preferredFormat
    expect(frag.targets[0]!.blend).toEqual(ADDITIVE_BLEND);
    expect(h.modules).toEqual([LENS_DROPLETS_SHADER]);

    // render pass
    expect(h.beginRenderPass).toHaveBeenCalledTimes(1);
    expect(h.renderPassDescs).toHaveLength(1);
    expect(h.renderPassDescs[0].label).toBe('LensDroplets');
    expect(h.renderPassDescs[0].colorAttachments).toHaveLength(1);
    expect(h.renderPassDescs[0].colorAttachments[0]).toMatchObject({ loadOp: 'load', storeOp: 'store', view: target });
    const pass = h.passes[0];
    expect(pass.pipeline).toBeTruthy();
    expect(pass.bindGroups).toEqual([bg]);
    expect(pass.draws).toEqual([3]);
    expect(pass.ended).toBe(true);
    expect(h.writes).toHaveLength(1);
    fx.destroy();
  });

  it('UBO 8 浮点：强度 / 时间（覆盖）/ aspect / 折射像素 / 视口 / 流痕 / 保留 0；resize 与 drawingBuffer 回退', () => {
    const h = makeHarness({ width: 1280, height: 720 });
    const fx = new LensDroplets(h.ctx, { intensity: 0.6 });
    fx.setSourceHistory(() => texView('hist'));
    const target = texView('T');
    // ① 未 resize：回退 context.drawingBufferWidth/Height
    fx.execute(h.encoder, target, 3.5);
    let u = lastWrite(h, 'LensDroplets.UBO').f32;
    expect(u).toHaveLength(8);
    expect(u[0]).toBeCloseTo(0.6, 6);
    expect(u[1]).toBe(3.5);
    expect(u[2]).toBeCloseTo(1280 / 720, 5);
    expect(u[3]).toBe(13);
    expect(u[4]).toBe(1280);
    expect(u[5]).toBe(720);
    expect(u[6]).toBe(1);
    expect(u[7]).toBe(0);
    // ② resize 后跟随；时间覆盖优先于 execute time
    fx.resize(1920, 1080);
    fx.execute(h.encoder, target, 3.5);
    u = lastWrite(h, 'LensDroplets.UBO').f32;
    expect(u[1]).toBe(3.5);
    expect(u[2]).toBeCloseTo(1920 / 1080, 5);
    expect(u[4]).toBe(1920);
    expect(u[5]).toBe(1080);
    fx.setTimeOverride(12.25);
    fx.execute(h.encoder, target, 3.5);
    expect(lastWrite(h, 'LensDroplets.UBO').f32[1]).toBe(12.25);
    fx.setTimeOverride(null);
    fx.execute(h.encoder, target, NaN);
    expect(lastWrite(h, 'LensDroplets.UBO').f32[1]).toBe(0); // 非有限时间 → 0
    // ③ 选项：折射像素 / 流痕强度，越界钳制
    const h2 = makeHarness();
    const fx2 = new LensDroplets(h2.ctx, { intensity: 2, refractionPx: 6.5, streakAmount: 0.25 });
    fx2.setSourceHistory(() => texView('hist'));
    fx2.execute(h2.encoder, target, 1);
    const u2 = lastWrite(h2, 'LensDroplets.UBO').f32;
    expect(u2[0]).toBe(1); // intensity 2 → 1
    expect(u2[3]).toBe(Math.fround(6.5));
    expect(u2[6]).toBe(Math.fround(0.25));
    const h3 = makeHarness();
    const fx3 = new LensDroplets(h3.ctx, { intensity: 1, refractionPx: 999, streakAmount: -5 });
    fx3.setSourceHistory(() => texView('hist'));
    fx3.execute(h3.encoder, target, 1);
    const u3 = lastWrite(h3, 'LensDroplets.UBO').f32;
    expect(u3[3]).toBe(32); // 上界
    expect(u3[6]).toBe(0); // 下界
    fx.destroy(); fx2.destroy(); fx3.destroy();
  });
});

// ── 6. 视图身份 / setTargetFormat ────────────────────────────────────────────

describe('LensDroplets：bind group 视图身份缓存 + setTargetFormat 幂等', () => {
  it('同一 history 视图重复 execute 不重建 bind group；视图身份变化才重建（V1 → V2 → V3）', () => {
    const h = makeHarness();
    const fx = new LensDroplets(h.ctx, { intensity: 0.7 });
    let source = texView('history-1');
    const getter = vi.fn(() => source);
    fx.setSourceHistory(getter);
    const target = texView('T');
    fx.execute(h.encoder, target, 1);
    expect(h.bindGroups).toHaveLength(1);
    expect(bindingResource(h.bindGroups[0], 1)).toBe(source);
    fx.execute(h.encoder, target, 2);
    fx.execute(h.encoder, target, 3);
    expect(h.bindGroups).toHaveLength(1); // 身份不变：复用
    expect(h.beginRenderPass).toHaveBeenCalledTimes(3);
    expect(h.buffers).toHaveLength(1); // 无重复分配
    expect(h.renderPipelines).toHaveLength(1);
    // 视图身份变化（如 resize 后 history RT 重建）→ 只重建 bind group
    const second = texView('history-2');
    source = second;
    fx.execute(h.encoder, target, 4);
    expect(h.bindGroups).toHaveLength(2);
    expect(bindingResource(h.bindGroups[1], 1)).toBe(second);
    expect(h.buffers).toHaveLength(1);
    expect(h.bgls).toHaveLength(1);
    expect(h.renderPipelines).toHaveLength(1);
    expect(h.samplers).toHaveLength(1);
    // 换成第三个身份同样重建（纯身份比对，不依赖历史）
    source = texView('history-3');
    fx.execute(h.encoder, target, 5);
    expect(h.bindGroups).toHaveLength(3);
    expect(bindingResource(h.bindGroups[2], 1)).toBe(source);
    fx.destroy();
  });

  it('setTargetFormat：同格式幂等零重建；切到 rgba16float 只重建管线（格式生效），UBO/BGL/BG 不动', () => {
    const h = makeHarness(); // 缺省 preferredFormat bgra8unorm
    const fx = new LensDroplets(h.ctx, { intensity: 0.9 });
    const histView = texView('hist');
    fx.setSourceHistory(() => histView);
    const target = texView('T');
    // 预处理前切格式：不分配任何东西
    fx.setTargetFormat('rgba16float');
    expect(h.renderPipelines).toHaveLength(0);
    expect(h.buffers).toHaveLength(0);
    fx.execute(h.encoder, target, 1);
    expect(h.renderPipelines).toHaveLength(1);
    expect((h.renderPipelines[0].fragment as GPUFragmentState).targets![0]!.format).toBe('rgba16float');
    const buffers = h.buffers.length;
    const bgls = h.bgls.length;
    const bgs = h.bindGroups.length;
    // 同格式：execute 多次仍幂等（EffectManager 每帧都会下发）
    fx.setTargetFormat('rgba16float');
    fx.setTargetFormat('rgba16float');
    fx.execute(h.encoder, target, 2);
    expect(h.renderPipelines).toHaveLength(1);
    // 切回另一格式：下一帧重建管线；资源身份类计数不变
    fx.setTargetFormat('bgra8unorm');
    fx.execute(h.encoder, target, 3);
    expect(h.renderPipelines).toHaveLength(2);
    expect((h.renderPipelines[1].fragment as GPUFragmentState).targets![0]!.format).toBe('bgra8unorm');
    expect(h.buffers.length).toBe(buffers);
    expect(h.bgls.length).toBe(bgls);
    expect(h.bindGroups.length).toBe(bgs);
    // 再次同格式：不重建
    fx.setTargetFormat('bgra8unorm');
    fx.execute(h.encoder, target, 4);
    expect(h.renderPipelines).toHaveLength(2);
    expect(h.bindGroups.length).toBe(bgs);
    expect(h.beginRenderPass).toHaveBeenCalledTimes(4);
    fx.destroy();
  });
});

// ── 7. 相机 / 天气输入 ───────────────────────────────────────────────────────

describe('LensDroplets：updateCamera + setWeatherInfluence（每帧喂强度）', () => {
  it('updateCamera 记录仰角余弦；setWeatherInfluence 自动套用；显式 elevationDot 优先；null → 0', () => {
    const fx = new LensDroplets(null);
    // 尚无相机信息 → 缺省全暴露
    expect(fx.cameraElevationDot).toBe(1);
    expect(fx.setWeatherInfluence({ rainIntensity: 0.8 })).toBeCloseTo(0.8, 12);
    expect(fx.intensity).toBeCloseTo(0.8, 12);
    // 仰视：全暴露
    fx.updateCamera({ position: { x: 0, y: 0, z: 1 }, direction: { x: 0, y: 0, z: 1 } });
    expect(fx.cameraElevationDot).toBeCloseTo(1, 12);
    expect(fx.setWeatherInfluence({ rainIntensity: 0.6, snowIntensity: 0.9 }))
      .toBeCloseTo(lensDropletIntensity({ rainIntensity: 0.6, elevationDot: 1 }), 12);
    // 俯视：强度 0（未重新喂之前旧值不变）
    fx.updateCamera({ position: { x: 0, y: 0, z: 1 }, direction: { x: 0, y: 0, z: -1 } });
    expect(fx.cameraElevationDot).toBeCloseTo(-1, 12);
    expect(fx.intensity).toBeCloseTo(0.6, 12);
    expect(fx.setWeatherInfluence({ rainIntensity: 0.6 })).toBe(0);
    // 水平远眺（波 F-C：地平线也结珠，dot 0 → ~0.75·rain）
    fx.updateCamera({ position: { x: 1, y: 2, z: 3 }, direction: { x: -2, y: 1, z: 0 } });
    expect(fx.cameraElevationDot).toBeCloseTo(0, 12);
    const horizon = fx.setWeatherInfluence({ rainIntensity: 1 });
    expect(horizon).toBeCloseTo(lensDropletIntensity({ rainIntensity: 1, elevationDot: 0 }), 12);
    expect(horizon).toBeCloseTo(0.7503, 3);
    // 显式 elevationDot 优先于相机
    fx.updateCamera({ position: { x: 0, y: 0, z: 1 }, direction: { x: 0, y: 0, z: -1 } });
    expect(fx.setWeatherInfluence({ rainIntensity: 0.5, elevationDot: 0.8 }))
      .toBeCloseTo(lensDropletIntensity({ rainIntensity: 0.5, elevationDot: 0.8 }), 12);
    // null → 0
    expect(fx.setWeatherInfluence(null)).toBe(0);
    expect(fx.intensity).toBe(0);
  });

  it('updateCamera 对缺字段 / 零向量 / 非有限桩退化安全（仰角回退 1）', () => {
    const fx = new LensDroplets(null);
    fx.updateCamera({ position: { x: 0, y: 0, z: 1 }, direction: { x: 0, y: 0, z: -1 } });
    expect(fx.cameraElevationDot).toBeCloseTo(-1, 12);
    fx.updateCamera({});
    expect(fx.cameraElevationDot).toBe(1);
    fx.updateCamera({ position: { x: 0, y: 0, z: 0 }, direction: { x: 0, y: 0, z: 1 } });
    expect(fx.cameraElevationDot).toBe(1);
    fx.updateCamera({ position: { x: NaN, y: 0, z: 1 }, direction: { x: 0, y: 0, z: 1 } });
    expect(fx.cameraElevationDot).toBe(1);
  });
});

// ── 8. destroy 幂等与 prepare 失败闸 ────────────────────────────────────────

describe('LensDroplets：destroy 幂等 / prepare 失败置闸（不静默吞错）', () => {
  it('destroy 释放 UBO 且幂等；之后 execute / prepare / setTargetFormat 均为空操作', () => {
    const h = makeHarness();
    const fx = new LensDroplets(h.ctx, { intensity: 1 });
    const getter = vi.fn(() => texView('hist'));
    fx.setSourceHistory(getter);
    const target = texView('T');
    fx.execute(h.encoder, target, 1);
    expect(h.beginRenderPass).toHaveBeenCalledTimes(1);
    expect(h.writes).toHaveLength(1);
    expect(getter).toHaveBeenCalledTimes(1);
    const ubo = h.buffers[0];
    fx.destroy();
    expect(ubo.destroyed).toBe(true);
    expect(ubo.destroy).toHaveBeenCalledTimes(1);
    expect(() => fx.destroy()).not.toThrow();
    expect(ubo.destroy).toHaveBeenCalledTimes(1); // 幂等：不重复销毁
    // destroy 后：execute 空操作（不取源、不写、不画、不分配）
    fx.execute(h.encoder, target, 2);
    fx.prepare();
    fx.setTargetFormat('rgba16float');
    fx.resize(640, 360);
    expect(h.beginRenderPass).toHaveBeenCalledTimes(1);
    expect(h.writes).toHaveLength(1);
    expect(getter).toHaveBeenCalledTimes(1);
    expect(h.buffers).toHaveLength(1);
    expect(h.renderPipelines).toHaveLength(1);
  });

  it('prepare 抛错（createRenderPipeline 失败）：置闸 + console.error 一次 + 释放已建资源；后续不再重试', () => {
    const h = makeHarness({ failPipeline: true });
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    try {
      const fx = new LensDroplets(h.ctx, { intensity: 1 });
      const getter = vi.fn(() => texView('hist'));
      fx.setSourceHistory(getter);
      const target = texView('T');
      expect(() => fx.execute(h.encoder, target, 1)).not.toThrow();
      expect(errSpy).toHaveBeenCalledTimes(1);
      expect(String(errSpy.mock.calls[0]?.[0])).toContain('LensDroplets');
      expect(h.beginRenderPass).not.toHaveBeenCalled();
      expect(h.writes).toHaveLength(0);
      expect(h.renderPipelines).toHaveLength(0);
      // 失败前已建的 UBO 等残留被释放（不泄漏）
      expect(h.buffers).toHaveLength(1);
      expect(h.buffers[0].destroyed).toBe(true);
      // 之后不再重试：不调 getter、不再报错、不分配
      fx.execute(h.encoder, target, 2);
      fx.prepare();
      expect(getter).toHaveBeenCalledTimes(1);
      expect(errSpy).toHaveBeenCalledTimes(1);
      expect(h.buffers).toHaveLength(1);
      expect(h.beginRenderPass).not.toHaveBeenCalled();
      fx.destroy();
      expect(errSpy).toHaveBeenCalledTimes(1);
    } finally {
      errSpy.mockRestore();
    }
  });
});
