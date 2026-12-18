/**
 * LightingPass 无阴影 + AP / 云影的扩展绑定组索引（F 清单包 C / C1 回归 spec）。
 *
 * 根因（2026-11-28 首次实证，2026-12-06 复核仍在）：
 *   `LightingPass.prepare()` 的显式管线布局按「BGL0、BGL1、(BGL2 阴影)、(BGL3 扩展组）」
 *   顺序拼接；页面没开阴影时 BGL2 不存在，云影 / 大气透视（AP）共用的扩展组被推到
 *   索引 2，而 `LightingShader` 的 AP / 云影 receiver 模块按 `@group(3)` 引用 →
 *   WebGPU 校验错误「The entry-point uses bindings in group 3 but PipelineLayout
 *   doesn't have a BindGroupLayout for this index」→ LightingPipeline 无效 → 每帧
 *   「Frame Encoder」整帧作废（14 页注入 AtmosphereSky + scene.aerialSource 即黑屏）。
 *
 * 修法：着色器用到组 3 而 CSSM 阴影未开时，一律在索引 2 插空占位 BGL（此前只有局部光 /
 * SSAO 的高级变体才插）。本 spec 用记录型桩 device 钉住：
 *   1. 无阴影 + AP / 云影：布局恰好 4 组、索引 2 是空占位、索引 3 是扩展组；execute 绑满 0–3；
 *   2. 有阴影：索引 2 是真实 CSSM BGL、不建占位（与改动前一致）；
 *   3. 全关：2 组、不建占位、execute 只绑 0/1（缺省路径零回归）；
 *   4. 全 64 组合不变量：着色器用到的每个组索引都落在显式布局内，且「用到组 2 ⟺ 索引 2
 *      是真实阴影 BGL」「没用到组 2 而用到组 3 ⟺ 索引 2 是占位」。
 *
 * 桩范式沿用 tests/localLightingPass.spec.ts（无真实 WebGPU；只记录 descriptor）。
 */
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { LightingPass } from '../../src/scene/passes/LightingPass';
import type {
  AerialReceiverBinding,
  CloudShadowReceiverBinding,
} from '../../src/scene/passes/LightingPass';
import type { ShadowReceiverBinding } from '../../src/shadow/ShadowMap';
import {
  LIGHTING_GROUP3_BINDINGS,
  LIGHTING_SHADER,
  LIGHTING_SHADER_AP,
  selectLightingShader,
} from '../../src/shaders/LightingShader';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Context } from '../../src/renderer/Context';

// ── 记录型桩 device ─────────────────────────────────────────────────────────

interface BglRec {
  label: string | undefined;
  entries: GPUBindGroupLayoutEntry[];
}

interface LayoutRec {
  label: string | undefined;
  bindGroupLayouts: BglRec[];
}

interface BgRec {
  label: string | undefined;
  layout: BglRec;
  entries: GPUBindGroupEntry[];
}

interface PipelineRec {
  label: string | undefined;
  /** 建管线前最后一个 createShaderModule 的源码（LightingPass 每次管管线配一个模块）。 */
  code: string;
  layout: LayoutRec;
}

interface MockHarness {
  ctx: Context;
  bgls: BglRec[];
  layouts: LayoutRec[];
  bindGroups: BgRec[];
  pipelines: PipelineRec[];
  buffers: { label: string; destroyed: boolean }[];
}

function makeHarness(): MockHarness {
  const h: MockHarness = {
    bgls: [],
    layouts: [],
    bindGroups: [],
    pipelines: [],
    buffers: [],
    ctx: null as unknown as Context,
  };
  let lastCode = '';
  const device = {
    createBuffer: (desc: GPUBufferDescriptor) => {
      const b = { label: desc.label ?? '', destroyed: false, destroy: vi.fn(() => { b.destroyed = true; }) };
      h.buffers.push(b);
      return b;
    },
    createSampler: (desc: GPUSamplerDescriptor) => ({ label: desc.label }),
    createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor): BglRec => {
      const rec: BglRec = { label: desc.label, entries: [...desc.entries] };
      h.bgls.push(rec);
      return rec;
    },
    createPipelineLayout: (desc: GPUPipelineLayoutDescriptor): GPUPipelineLayout => {
      const rec: LayoutRec = { label: desc.label, bindGroupLayouts: desc.bindGroupLayouts as BglRec[] };
      h.layouts.push(rec);
      return { label: desc.label, getBindGroupLayout: (i: number) => rec.bindGroupLayouts[i] } as unknown as GPUPipelineLayout;
    },
    createShaderModule: (desc: GPUShaderModuleDescriptor) => {
      lastCode = desc.code as string;
      return { label: desc.label };
    },
    createRenderPipeline: (desc: GPURenderPipelineDescriptor) => {
      const rec: PipelineRec = { label: desc.label, code: lastCode, layout: h.layouts[h.layouts.length - 1] };
      h.pipelines.push(rec);
      return { label: desc.label };
    },
    createBindGroup: (desc: GPUBindGroupDescriptor): GPUBindGroup => {
      const rec: BgRec = {
        label: desc.label,
        layout: desc.layout as unknown as BglRec,
        entries: [...desc.entries],
      };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: { writeBuffer: vi.fn(), writeTexture: vi.fn() },
  };
  h.ctx = {
    initialized: true,
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 64,
    drawingBufferHeight: 64,
    writeBuffer: vi.fn(),
  } as unknown as Context;
  return h;
}

function makeEncoder(): { encoder: GPUCommandEncoder; renderPass: Record<string, ReturnType<typeof vi.fn>> } {
  const renderPass = {
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    draw: vi.fn(),
    end: vi.fn(),
  };
  const encoder = {
    beginRenderPass: vi.fn(() => renderPass),
  } as unknown as GPUCommandEncoder;
  return { encoder, renderPass };
}

function makeGBufferFake(): GBufferPass {
  return {
    textures: {
      albedoView: { label: 'gb.albedo' },
      normalView: { label: 'gb.normal' },
      worldPosView: { label: 'gb.worldPos' },
      // W1：BGL1 binding 4/5/6 恒声明、BG1 恒绑（缺这些视图会绑 undefined）
      depthView: { label: 'gb.depth' },
      materialView: { label: 'gb.material' },
      emissiveView: { label: 'gb.emissive' },
    },
    sampler: { label: 'gb.sampler' },
  } as unknown as GBufferPass;
}

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { TEXTURE_BINDING: 0x100, STORAGE_BINDING: 0x80, COPY_DST: 0x08, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40, COPY_DST: 0x08 };
});

const SHADOW_SRC = {
  ubo: { label: 'shadowUbo' },
  textureView: { label: 'shadowTex' },
  comparisonSampler: { label: 'shadowCmp' },
} as unknown as ShadowReceiverBinding;

const CLOUD_SRC = {
  view: { label: 'cloudShadowView' },
  ubo: { label: 'cloudShadowUbo' },
  sampler: { label: 'cloudShadowSampler' },
} as unknown as CloudShadowReceiverBinding;

const AERIAL_SRC = {
  view: { label: 'skyView' },
  atmosphereParamsBuffer: { label: 'atmosphereParamsBuffer' },
  sunDir: [0, 0, 1],
} as unknown as AerialReceiverBinding;

const LOCAL_UBO = { label: 'Scene.LocalLightUBO' } as unknown as GPUBuffer;
const AO_VIEW = { label: 'SsaoPass.AOView' } as unknown as GPUTextureView;
const AO_SAMPLER = { label: 'SsaoPass.LinearClamp' } as unknown as GPUSampler;

interface Combo {
  hdr: boolean;
  shadow: boolean;
  cloud: boolean;
  aerial: boolean;
  local: boolean;
  ssao: boolean;
}

/** 按组合接线后执行一帧，返回桩记录 + render pass 的 setBindGroup 调用。 */
function build(c: Combo) {
  const h = makeHarness();
  const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
  if (c.hdr) pass.setHdrOutput(true);
  pass.setShadowSource(c.shadow ? SHADOW_SRC : null);
  pass.setCloudShadowSource(c.cloud ? CLOUD_SRC : null);
  pass.setAerialSource(c.aerial ? AERIAL_SRC : null);
  pass.setLocalLights(c.local ? LOCAL_UBO : null);
  pass.setSsaoSource(c.ssao ? { view: AO_VIEW, sampler: AO_SAMPLER } : null);
  // 全关时每个 setter 都因「同引用」早退，没人触发 prepare（线上由 Scene 构造期显式调用一次）
  if (h.pipelines.length === 0) pass.prepare();
  const { encoder, renderPass } = makeEncoder();
  pass.execute(encoder, {} as GPUTextureView, 1.0);
  return { h, pass, renderPass };
}

const lastPipeline = (h: MockHarness): PipelineRec => h.pipelines[h.pipelines.length - 1];

/** WGSL 源码里声明过的组索引（升序去重）。 */
function usedGroups(wgsl: string): number[] {
  const set = new Set<number>();
  for (const m of wgsl.matchAll(/@group\((\d+)\)/g)) set.add(Number(m[1]));
  return [...set].sort((a, b) => a - b);
}

const bindingsOf = (bgl: BglRec): number[] => bgl.entries.map((e) => e.binding);
const boundIndices = (renderPass: Record<string, ReturnType<typeof vi.fn>>): number[] =>
  renderPass.setBindGroup.mock.calls.map((c) => c[0] as number);

const PLACEHOLDER_BGL = 'Lighting.BGL2Placeholder';
const PLACEHOLDER_BG = 'Lighting.BG2Placeholder';

/**
 * 显式布局 ↔ 着色器组索引一致性（WebGPU 管线校验的 CPU 镜像）：
 *  - 布局组数 = 着色器用到的最大组索引 + 1（不多不少）；
 *  - 用到组 2 ⟺ 索引 2 是真实 CSSM BGL；没用到组 2 而用到组 3 ⟺ 索引 2 是空占位；
 *  - 用到组 3 ⟺ 索引 3 是扩展组；
 *  - 占位 BGL 只在「组 3 被用而组 2 没被用」时创建。
 */
function expectLayoutMatchesShader(h: MockHarness): LayoutRec {
  const pipe = lastPipeline(h);
  const layout = pipe.layout;
  const groups = usedGroups(pipe.code);
  const maxGroup = Math.max(...groups);
  const uses2 = groups.includes(2);
  const uses3 = groups.includes(3);
  expect(groups).toEqual([0, 1, ...(uses2 ? [2] : []), ...(uses3 ? [3] : [])]);
  expect(layout.bindGroupLayouts).toHaveLength(maxGroup + 1);
  expect(layout.bindGroupLayouts[0].label).toBe('Lighting.BGL0');
  expect(layout.bindGroupLayouts[1].label).toBe('Lighting.BGL1');
  expect(layout.bindGroupLayouts[2]?.label).toBe(uses2 ? 'Lighting.BGL2' : (uses3 ? PLACEHOLDER_BGL : undefined));
  if (!uses2) expect(layout.bindGroupLayouts[2]?.entries ?? []).toEqual([]);
  expect(layout.bindGroupLayouts[3]?.label).toBe(uses3 ? 'Lighting.BGL3' : undefined);
  // 占位 BGL 是否「曾经」创建属于历史（运行时切换后复用），这里只断言当前布局的索引归属；
  // 「没用到组 3 就不该创建占位」由缺省全关 / 有阴影两个用例单独钉。
  return layout;
}

// ── 1. 目标缺陷：无阴影 + AP / 云影 ──────────────────────────────────────────

describe('LightingPass 无阴影 + AP / 云影：扩展组必须落在索引 3（索引 2 补空占位）', () => {
  it('无阴影 + AP：布局恰好 4 组，索引 2 = 空占位 BGL，索引 3 = AP 扩展组 [4,5,6,7]；execute 依次绑 0/1/2/3', () => {
    const { h, renderPass } = build({ hdr: false, shadow: false, cloud: false, aerial: true, local: false, ssao: false });
    const layout = expectLayoutMatchesShader(h);

    expect(layout.bindGroupLayouts[2].label).toBe(PLACEHOLDER_BGL);
    expect(layout.bindGroupLayouts[2].entries).toEqual([]);
    const bgl3 = layout.bindGroupLayouts[3];
    expect(bgl3.label).toBe('Lighting.BGL3');
    expect(bindingsOf(bgl3)).toEqual([
      LIGHTING_GROUP3_BINDINGS.aerialUbo,
      LIGHTING_GROUP3_BINDINGS.aerialTex,
      LIGHTING_GROUP3_BINDINGS.aerialSampler,
      LIGHTING_GROUP3_BINDINGS.aerialAtmoUbo,
    ]);
    expect(bgl3.entries[0]).toMatchObject({ visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } });
    expect(bgl3.entries[3]).toMatchObject({ buffer: { type: 'uniform', minBindingSize: 64 } });

    // 着色器 = 无阴影的 AP 变体（声明 @group(3)、不声明 @group(2)）
    expect(lastPipeline(h).code).toBe(LIGHTING_SHADER_AP);
    expect(usedGroups(lastPipeline(h).code)).toEqual([0, 1, 3]);

    // bind group：占位组 + 扩展组（AerialParams UBO + skyView + 采样器 + AtmosphereParams）
    const bg2 = h.bindGroups.find((b) => b.label === PLACEHOLDER_BG);
    const bg3 = h.bindGroups.find((b) => b.label === 'Lighting.BG3');
    expect(bg2).toBeDefined();
    expect(bg2!.entries).toEqual([]);
    expect(bg2!.layout).toBe(layout.bindGroupLayouts[2]);
    expect(bg3!.layout).toBe(bgl3);
    expect(bg3!.entries.map((e) => e.binding)).toEqual([4, 5, 6, 7]);
    expect(bg3!.entries[1].resource).toBe(AERIAL_SRC.view);
    expect(bg3!.entries[3].resource).toEqual({ buffer: AERIAL_SRC.atmosphereParamsBuffer });

    expect(boundIndices(renderPass)).toEqual([0, 1, 2, 3]);
    const calls = renderPass.setBindGroup.mock.calls;
    expect((calls[2][1] as BgRec).label).toBe(PLACEHOLDER_BG);
    expect(calls[3][1]).toBe(bg3);
    expect(renderPass.draw).toHaveBeenCalledWith(3);
  });

  it('无阴影 + 云影：4 组，占位在索引 2，扩展组 = 云影 [0,1,2]', () => {
    const { h, renderPass } = build({ hdr: false, shadow: false, cloud: true, aerial: false, local: false, ssao: false });
    const layout = expectLayoutMatchesShader(h);
    expect(layout.bindGroupLayouts[2].label).toBe(PLACEHOLDER_BGL);
    expect(bindingsOf(layout.bindGroupLayouts[3])).toEqual([0, 1, 2]);
    expect(boundIndices(renderPass)).toEqual([0, 1, 2, 3]);
    expect((renderPass.setBindGroup.mock.calls[2][1] as BgRec).label).toBe(PLACEHOLDER_BG);
  });

  it('无阴影 + 云影 + AP：4 组，占位在索引 2，扩展组 = [0,1,2,4,5,6,7]', () => {
    const { h, renderPass } = build({ hdr: false, shadow: false, cloud: true, aerial: true, local: false, ssao: false });
    const layout = expectLayoutMatchesShader(h);
    expect(layout.bindGroupLayouts[2].label).toBe(PLACEHOLDER_BGL);
    expect(bindingsOf(layout.bindGroupLayouts[3])).toEqual([0, 1, 2, 4, 5, 6, 7]);
    expect(boundIndices(renderPass)).toEqual([0, 1, 2, 3]);
  });

  it('无阴影 + AP + HDR（postProcess 链）：布局形状不随 HDR 变，目标格式 = 离屏 rgba16float', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'rgba16float');
    pass.setAerialSource(AERIAL_SRC);
    pass.setHdrOutput(true);
    const { encoder, renderPass } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView, 1.0);
    const layout = expectLayoutMatchesShader(h);
    expect(layout.bindGroupLayouts[2].label).toBe(PLACEHOLDER_BGL);
    expect(bindingsOf(layout.bindGroupLayouts[3])).toEqual([4, 5, 6, 7]);
    expect(lastPipeline(h).code).toBe(selectLightingShader(true, false, false, true));
    expect(boundIndices(renderPass)).toEqual([0, 1, 2, 3]);
  });

  it('占位 BGL / 占位 bind group 跨多次 prepare 只建一次（切换 HDR、AP 换壳、云影开关都复用）', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'rgba16float');
    pass.setAerialSource(AERIAL_SRC);
    pass.setHdrOutput(true);
    pass.setCloudShadowSource(CLOUD_SRC);
    pass.setCloudShadowSource(null);
    expectLayoutMatchesShader(h);
    expect(h.bgls.filter((b) => b.label === PLACEHOLDER_BGL)).toHaveLength(1);
    expect(h.bindGroups.filter((b) => b.label === PLACEHOLDER_BG)).toHaveLength(1);
    expect(h.pipelines).toHaveLength(4); // AP → HDR → +云影 → −云影
  });
});

// ── 2. 不该变的路径 ─────────────────────────────────────────────────────────

describe('LightingPass 占位修复不改变既有路径', () => {
  it('有阴影 + AP：索引 2 是真实 CSSM BGL（不建占位）——与改动前一致', () => {
    const { h, renderPass } = build({ hdr: false, shadow: true, cloud: false, aerial: true, local: false, ssao: false });
    const layout = expectLayoutMatchesShader(h);
    expect(layout.bindGroupLayouts).toHaveLength(4);
    expect(layout.bindGroupLayouts[2].label).toBe('Lighting.BGL2');
    expect(bindingsOf(layout.bindGroupLayouts[2])).toEqual([0, 1, 2]);
    expect(bindingsOf(layout.bindGroupLayouts[3])).toEqual([4, 5, 6, 7]);
    expect(h.bgls.some((b) => b.label === PLACEHOLDER_BGL)).toBe(false);
    expect(h.bindGroups.some((b) => b.label === PLACEHOLDER_BG)).toBe(false);
    const calls = renderPass.setBindGroup.mock.calls;
    expect(calls.map((c) => c[0])).toEqual([0, 1, 2, 3]);
    expect((calls[2][1] as BgRec).label).toBe('Lighting.BG2');
  });

  it('缺省全关：2 组、不建占位、原变体、execute 只绑 0/1（缺省路径零回归）', () => {
    const { h, renderPass } = build({ hdr: false, shadow: false, cloud: false, aerial: false, local: false, ssao: false });
    expect(lastPipeline(h).code).toBe(LIGHTING_SHADER);
    expect(lastPipeline(h).layout.bindGroupLayouts).toHaveLength(2);
    expect(h.bgls.some((b) => b.label === PLACEHOLDER_BGL)).toBe(false);
    expect(h.bindGroups.some((b) => b.label === PLACEHOLDER_BG)).toBe(false);
    expect(boundIndices(renderPass)).toEqual([0, 1]);
    expect(renderPass.draw).toHaveBeenCalledWith(3);
  });

  it('运行时切换：开阴影 → 关阴影（AP 仍在，占位接管索引 2）→ 摘 AP（回到 2 组，execute 不再绑 2/3）', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');

    pass.setAerialSource(AERIAL_SRC);
    pass.setShadowSource(SHADOW_SRC);
    let layout = expectLayoutMatchesShader(h);
    expect(layout.bindGroupLayouts[2].label).toBe('Lighting.BGL2');

    pass.setShadowSource(null);
    layout = expectLayoutMatchesShader(h);
    expect(layout.bindGroupLayouts[2].label).toBe(PLACEHOLDER_BGL);
    expect(bindingsOf(layout.bindGroupLayouts[3])).toEqual([4, 5, 6, 7]);
    let r = makeEncoder();
    pass.execute(r.encoder, {} as GPUTextureView, 1.0);
    expect((r.renderPass.setBindGroup.mock.calls[2][1] as BgRec).label).toBe(PLACEHOLDER_BG);

    pass.setAerialSource(null);
    expectLayoutMatchesShader(h);
    expect(lastPipeline(h).code).toBe(LIGHTING_SHADER);
    expect(lastPipeline(h).layout.bindGroupLayouts).toHaveLength(2);
    r = makeEncoder();
    pass.execute(r.encoder, {} as GPUTextureView, 1.0);
    expect(boundIndices(r.renderPass)).toEqual([0, 1]);
  });

  it('AP 工厂每帧换壳（skyView / atmosphereParams 资源身份不变）不重建管线', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.setAerialSource(AERIAL_SRC);
    const n = h.pipelines.length;
    pass.setAerialSource({ ...AERIAL_SRC, sunDir: [1, 0, 0] });
    expect(h.pipelines).toHaveLength(n);
    const stored = (pass as unknown as { _aerialSource: AerialReceiverBinding | null })._aerialSource;
    expect(stored && stored.sunDir).toEqual([1, 0, 0]);
  });
});

// ── 3. 全组合不变量 ─────────────────────────────────────────────────────────

const COMBOS: Combo[] = [];
for (const hdr of [false, true]) {
  for (const shadow of [false, true]) {
    for (const cloud of [false, true]) {
      for (const aerial of [false, true]) {
        for (const local of [false, true]) {
          for (const ssao of [false, true]) {
            COMBOS.push({ hdr, shadow, cloud, aerial, local, ssao });
          }
        }
      }
    }
  }
}

describe('全 64 组合：显式布局覆盖着色器用到的每个组索引（hdr × 阴影 × 云影 × AP × 局部光 × SSAO）', () => {
  it.each(COMBOS.map((c) => [c] as [Combo]))('%j', (c) => {
    const { h, renderPass } = build(c);
    const layout = expectLayoutMatchesShader(h);
    // execute 绑定的组索引序列 = 布局的全部组（不多绑、不漏绑）
    expect(boundIndices(renderPass)).toEqual(layout.bindGroupLayouts.map((_, i) => i));
    // 扩展组 binding 并集与着色器变体一一对应（选择逻辑单一来源）
    const advanced = c.local || c.ssao ? { localLights: c.local, ssao: c.ssao } : false;
    expect(lastPipeline(h).code).toBe(selectLightingShader(c.hdr, c.shadow, c.cloud, c.aerial, advanced));
    if (c.cloud || c.aerial || c.local || c.ssao) {
      const expected: number[] = [
        ...(c.cloud ? [0, 1, 2] : []),
        ...(c.aerial ? [4, 5, 6, 7] : []),
        ...(c.local ? [8] : []),
        ...(c.ssao ? [9, 10] : []),
      ];
      expect(bindingsOf(layout.bindGroupLayouts[3])).toEqual(expected);
      const bg3 = h.bindGroups[h.bindGroups.length - 1];
      expect(bg3.label).toBe('Lighting.BG3');
      expect(bg3.entries.map((e) => e.binding)).toEqual(expected);
    }
  });
});
