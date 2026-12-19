import { afterEach, describe, expect, it, vi } from 'vitest';
import { GBUFFER_SHADER, GBUFFER_PBR_SHADER, PBR_MATERIAL_OFFSETS, PBR_MATERIAL_UBO_SIZE } from '../../src/shaders/GBufferShader';
import {
  SHADOW_CUTOUT_FRAGMENT_ENTRY_POINT,
  SHADOW_CUTOUT_VERTEX_ENTRY_POINT,
  SHADOW_DEPTH_CUTOUT_SHADER,
  SHADOW_DEPTH_SHADER,
} from '../../src/shaders/ShadowShader';
import { SHADOW_CASCADE_COUNT, ShadowMap } from '../../src/shadow/ShadowMap';
import { getPbrMaterialBindGroupLayout } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import {
  LAYOUT_RULES,
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  layoutStruct,
  reconcileOffsets,
  ruleSensitivity,
  structDef,
} from '../shaders/wgslUniformLayout';

/**
 * W3 · R2：alpha 裁切阴影（PBR + alphaMode=MASK 的投影图元投出带孔的影子）。
 *
 * 契约：
 *  1. `SHADOW_DEPTH_SHADER`（legacy depth-only）文本不变：无 fragment 阶段 / 无 discard；
 *      非 MASK caster 的管线、绑定与此前逐字相同。
 *  2. 独立模块 `SHADOW_DEPTH_CUTOUT_SHADER`：`vs_cutout` 三条裁剪路径与 `vs_main` 同式 + 输出 uv；
 *      `fs_alpha` 采样组 1 baseColor × `baseColorFactor.a`，`< params1.x`（alphaCutoff）→ discard，
 *      MASK 位判据与 `GBufferShader.fs_pbr` 同式；`PbrMaterial` 布局 = `PBR_MATERIAL_OFFSETS`；
 *      `ModelUniforms` / `ShadowView` 与旧模块逐字相同（组 0 / 1 共享绑定）。
 *  3. `ShadowMap.execute`（记录型桩 device）：MASK caster 选裁切管线并 `setBindGroup(2, pbrBindGroup)`；
 *      OPAQUE caster 不切管线、不绑组 2；双面 caster 选 cull none；MASK 且组 2 绑定为 null（首帧 /
 *      从未入镜，drawPbr 未建）→ 按需调 `ensurePbrMaterialBindGroup` 建出后走裁切管线，仍返回 null 才
 *      退回普通深度管线；裁切管线走异步构建（未 resolve 前退回普通深度管线，resolve 后下一帧缓存复用）；
 *      reject 才置失败闸（普通阴影继续、记录一次 error）；`setPbrMaterialBGL` 幂等。
 *      红-proof：删掉 `fs_alpha` 里的 `discard;` → 文本断言必红；真机阴影洞测试由独立检查负责。
 */

// node 环境无 WebGPU 全局枚举（ShadowMap.prepare 读 usage 位标志；范式照 tests/shadow/shadowCasterCulling.spec.ts）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= { TEXTURE_BINDING: 0x08, COPY_DST: 0x04, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x02 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= { MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40, COPY_DST: 0x08, COPY_SRC: 0x04, STORAGE: 0x80 };

afterEach(() => {
  vi.restoreAllMocks();
});

/** 取出 `struct 名 { ... }` 的整段文本（含换行与注释）。 */
function structText(wgsl: string, name: string): string {
  const m = new RegExp(`struct ${name} \\{[\\s\\S]*?\\n\\}`).exec(wgsl);
  if (!m) throw new Error(`这段 WGSL 里没有 struct ${name}`);
  return m[0];
}
const count = (text: string, needle: string): number => text.split(needle).length - 1;

function stripWgslComments(wgsl: string): string {
  return wgsl.split('\n').map((l) => l.replace(/\/\/.*$/, '')).join('\n').replace(/\/\*[\s\S]*?\*\//g, '');
}
function braceBalanced(wgsl: string): boolean {
  let depth = 0;
  for (const ch of stripWgslComments(wgsl)) {
    if (ch === '{') depth++;
    else if (ch === '}') { depth--; if (depth < 0) return false; }
  }
  return depth === 0;
}
/** 精简 WGSL 静态守卫（未解析调用 / 大写未定义常量 / 重复 fn / 保留字声明）。 */
const WGSL_BUILTINS = new Set([
  'vec2', 'vec3', 'vec4', 'mat4x4', 'f32', 'u32', 'i32', 'bool', 'array', 'dot', 'cross', 'length', 'normalize',
  'min', 'max', 'select', 'smoothstep', 'textureSample',
]);
function wgslGuard(wgsl: string): string[] {
  const cleaned = stripWgslComments(wgsl);
  const bad: string[] = [];
  const defined = new Set<string>();
  for (const m of cleaned.matchAll(/\bfn\s+([a-zA-Z_]\w*)\s*[<(]/g)) defined.add(m[1]);
  const fnCounts = new Map<string, number>();
  for (const m of cleaned.matchAll(/\bfn\s+([A-Za-z_]\w*)\s*[(<]/g)) fnCounts.set(m[1], (fnCounts.get(m[1]) ?? 0) + 1);
  for (const [n, c] of fnCounts) if (c > 1) bad.push(`重复 fn ${n}`);
  for (const m of cleaned.matchAll(/(?<![.\w@$])([a-zA-Z_]\w*)\s*\(/g)) {
    const name = m[1];
    if (['if', 'for', 'return', 'discard', 'let', 'var', 'const', 'fn', 'struct'].includes(name)) continue;
    if (!defined.has(name) && !WGSL_BUILTINS.has(name)) bad.push(`未解析调用 ${name}(`);
  }
  const consts = new Set<string>();
  for (const m of cleaned.matchAll(/\bconst\s+([A-Za-z_]\w*)/g)) consts.add(m[1]);
  for (const m of cleaned.matchAll(/\b([A-Z][A-Z0-9_]{1,})\b/g)) {
    if (!consts.has(m[1])) bad.push(`未定义常量 ${m[1]}`);
  }
  return bad;
}

// ── 1. 旧模块零改动 ───────────────────────────────────────────────────────────

describe('R2 零回归：SHADOW_DEPTH_SHADER 仍是 legacy depth-only（无 fragment / 无 discard）', () => {
  it('文本不变：无 @fragment、无 discard、无 fs_alpha / vs_cutout、单个 @vertex vs_main', () => {
    expect(SHADOW_DEPTH_SHADER).toContain('@vertex\nfn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32>');
    expect(count(SHADOW_DEPTH_SHADER, '@vertex')).toBe(1);
    expect(count(SHADOW_DEPTH_SHADER, '@fragment')).toBe(0);
    expect(SHADOW_DEPTH_SHADER).not.toContain('discard');
    expect(SHADOW_DEPTH_SHADER).not.toContain('fs_alpha');
    expect(SHADOW_DEPTH_SHADER).not.toContain('vs_cutout');
    expect(SHADOW_DEPTH_SHADER).not.toContain('PbrMaterial');
    expect(SHADOW_DEPTH_SHADER).not.toContain('baseColorTexture');
    expect(count(SHADOW_DEPTH_SHADER, 'return shadowView.lightRotProj * vec4<f32>(pRelCenter, 1.0);')).toBe(3);
  });

  it('入口名常量与模块对得上（vs_cutout / fs_alpha）', () => {
    expect(SHADOW_CUTOUT_VERTEX_ENTRY_POINT).toBe('vs_cutout');
    expect(SHADOW_CUTOUT_FRAGMENT_ENTRY_POINT).toBe('fs_alpha');
    expect(SHADOW_DEPTH_CUTOUT_SHADER).toContain(`fn ${SHADOW_CUTOUT_VERTEX_ENTRY_POINT}(`);
    expect(SHADOW_DEPTH_CUTOUT_SHADER).toContain(`fn ${SHADOW_CUTOUT_FRAGMENT_ENTRY_POINT}(`);
  });
});

// ── 2. 裁切模块文本契约 ───────────────────────────────────────────────────────

describe('R2 SHADOW_DEPTH_CUTOUT_SHADER 文本契约', () => {
  it('ModelUniforms / ShadowView / PbrMaterial 与旧模块（及 GBufferShader）逐字相同；PbrMaterial 布局 = PBR_MATERIAL_OFFSETS', () => {
    expect(structText(SHADOW_DEPTH_CUTOUT_SHADER, 'ModelUniforms')).toBe(structText(SHADOW_DEPTH_SHADER, 'ModelUniforms'));
    expect(structText(SHADOW_DEPTH_CUTOUT_SHADER, 'ModelUniforms')).toBe(structText(GBUFFER_SHADER, 'ModelUniforms'));
    expect(structText(SHADOW_DEPTH_CUTOUT_SHADER, 'ShadowView')).toBe(structText(SHADOW_DEPTH_SHADER, 'ShadowView'));
    // PbrMaterial：去注释后与 GBUFFER_PBR_SHADER 的同一段逐字相同（布局单一来源）
    expect(structText(stripWgslComments(SHADOW_DEPTH_CUTOUT_SHADER), 'PbrMaterial'))
      .toBe(structText(stripWgslComments(GBUFFER_PBR_SHADER), 'PbrMaterial'));

    const defs = collectWgslDefs(blankWgslComments(SHADOW_DEPTH_CUTOUT_SHADER));
    const pbr = structDef(defs, 'PbrMaterial');
    expect(pbr.members.map((m) => m.name)).toEqual(['baseColorFactor', 'params0', 'emissiveFactor', 'params1']);
    expect(reconcileOffsets(pbr, defs, PBR_MATERIAL_OFFSETS, PBR_MATERIAL_UBO_SIZE)).toEqual([]);
    expect(isRuleSensitive(ruleSensitivity(pbr, defs))).toBe(false);
    for (const rule of LAYOUT_RULES) {
      const view = layoutStruct(structDef(defs, 'ShadowView'), defs, rule);
      expect(view.offsets).toEqual({ lightRotProj: 0, centerHi: 64, centerLo: 80 });
      const model = layoutStruct(structDef(defs, 'ModelUniforms'), defs, rule);
      expect(model.offsets).toEqual({ modelMatrix: 0, normalMatrix: 64, originHi: 128, originLo: 144 });
    }
  });

  it('绑定：组 0 ShadowView / 组 1 model + baseColorTexture + baseColorSampler / 组 2 PbrMaterial；@group ≤ 2、配平、守卫', () => {
    const src = SHADOW_DEPTH_CUTOUT_SHADER;
    for (const line of [
      '@group(0) @binding(0) var<uniform> shadowView : ShadowView;',
      '@group(1) @binding(0) var<uniform> model : ModelUniforms;',
      '@group(1) @binding(1) var baseColorTexture : texture_2d<f32>;',
      '@group(1) @binding(2) var baseColorSampler : sampler;',
      '@group(2) @binding(0) var<uniform> pbrMaterial : PbrMaterial;',
    ]) {
      expect(src).toContain(line);
    }
    expect(Math.max(...[...src.matchAll(/@group\((\d+)\)/g)].map((m) => Number(m[1])))).toBe(2);
    expect(braceBalanced(src)).toBe(true);
    expect(wgslGuard(src), wgslGuard(src).join('\n')).toEqual([]);
    expect(count(src, '@vertex')).toBe(1);
    expect(count(src, '@fragment')).toBe(1);
  });

  it('vs_cutout：三条裁剪路径与 vs_main 同式（各写一次无平移矩阵 × rel）、输出 @location(0) uv、输入 @location(0) + @location(2)', () => {
    const src = SHADOW_DEPTH_CUTOUT_SHADER;
    expect(src).toContain('@location(0) position : vec3<f32>,');
    expect(src).toContain('@location(2) uv       : vec2<f32>,');
    expect(src).toContain('@location(0) uv                 : vec2<f32>,');
    expect(src).toContain('out.uv = in.uv;');
    for (const needle of [
      'if (model.originHi.w > 1.5) {',
      '} else if (model.originHi.w > 0.5) {',
      'let pRelCenter = local + model.originLo.xyz',
      '+ (model.originHi.xyz - shadowView.centerHi.xyz)',
      '- shadowView.centerLo.xyz;',
      'let dHi = model.originHi.xyz - shadowView.centerHi.xyz;',
      'let dLo = model.originLo.xyz - shadowView.centerLo.xyz;',
      'let pRelCenter = in.position + dHi + dLo;',
      'let worldPos4 = model.modelMatrix * vec4<f32>(in.position, 1.0);',
      'let pRelCenter = worldPos4.xyz - shadowView.centerHi.xyz - shadowView.centerLo.xyz;',
    ]) {
      expect(src).toContain(needle);
    }
    expect(count(src, 'out.clipPosition = shadowView.lightRotProj * vec4<f32>(pRelCenter, 1.0);')).toBe(3);
    // 不声明法线输入（location 1）——顶点槽只给 position / uv
    expect(src).not.toContain('@location(1)');
  });

  it('fs_alpha：采样 baseColor × baseColorFactor.a，MASK 位判据 + alpha < alphaCutoff → discard；无颜色输出', () => {
    const src = SHADOW_DEPTH_CUTOUT_SHADER;
    expect(src).toContain('fn fs_alpha(in: CutoutVertexOutput) {');
    expect(src).toContain('let flags = u32(pbrMaterial.params1.y);');
    expect(src).toContain('let baseTexel = textureSample(baseColorTexture, baseColorSampler, in.uv);');
    expect(src).toContain('let baseAlpha = baseTexel.a * pbrMaterial.baseColorFactor.a;');
    expect(src).toContain('const PBR_FLAG_ALPHA_MASK: u32 = 16u;');
    expect(src).toContain('if ((flags & PBR_FLAG_ALPHA_MASK) != 0u) {');
    expect(src).toContain('if (baseAlpha < pbrMaterial.params1.x) {');
    expect(count(src, 'discard;')).toBe(1);
    // 与 GBufferShader.fs_pbr 的 MASK 判据同式（flags 位 + alpha < cutoff）
    const gPbr = stripWgslComments(GBUFFER_PBR_SHADER);
    expect(gPbr).toContain('if ((flags & PBR_FLAG_ALPHA_MASK) != 0u) {');
    expect(gPbr).toContain('if (baseAlpha < pbrMaterial.params1.x) {');
  });
});

// ── 3. ShadowMap.execute：裁切管线选择与组 2 绑定（记录型桩 device）────────────

interface PipelineRec { label: string | undefined; desc: GPURenderPipelineDescriptor }
interface LayoutRec { label: string | undefined; bindGroupLayouts: unknown[] }
interface Harness {
  context: Context;
  encoder: GPUCommandEncoder;
  pipelines: PipelineRec[];
  layouts: LayoutRec[];
  layoutOf: WeakMap<object, LayoutRec>;
  modules: { code: string; label: string | undefined }[];
  calls: Array<{ pass: number; fn: string; args: unknown[] }>;
  errors: string[];
  /** 清空 calls 后把 pass 计数也归零（下一次 execute 的录制从 pass 0 起）。 */
  resetPasses: () => void;
}

function makeHarness(options: { failCutout?: boolean; syncPipelines?: boolean } = {}): Harness {
  const pipelines: PipelineRec[] = [];
  const layouts: LayoutRec[] = [];
  const layoutOf = new WeakMap<object, LayoutRec>();
  const modules: { code: string; label: string | undefined }[] = [];
  const calls: Array<{ pass: number; fn: string; args: unknown[] }> = [];
  const errors: string[] = [];
  vi.spyOn(console, 'error').mockImplementation((...args: unknown[]) => { errors.push(args.map(String).join(' ')); });
  const createPipeline = (d: GPURenderPipelineDescriptor): GPURenderPipeline => {
    if (options.failCutout && typeof d.label === 'string' && d.label.includes('Cutout')) {
      throw new Error('mock: cutout pipeline rejected');
    }
    pipelines.push({ label: d.label, desc: d });
    const layout = d.layout as unknown as object;
    const rec = layoutOf.get(layout);
    return {
      label: d.label,
      getBindGroupLayout: (i: number) => rec?.bindGroupLayouts[i],
    } as unknown as GPURenderPipeline;
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', destroy: () => undefined }),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    createShaderModule: (d: GPUShaderModuleDescriptor) => {
      modules.push({ code: d.code as string, label: d.label });
      return { label: d.label };
    },
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => ({ label: d.label }),
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor): GPUPipelineLayout => {
      const rec: LayoutRec = { label: d.label, bindGroupLayouts: d.bindGroupLayouts as unknown[] };
      layouts.push(rec);
      const handle = { label: d.label };
      layoutOf.set(handle, rec);
      return handle as unknown as GPUPipelineLayout;
    },
    createRenderPipeline: createPipeline,
    // 异步管线 API（真实 WebGPU 语义：校验失败以 Promise reject 呈现；未 resolve 前调用方拿不到管线）。
    ...(options.syncPipelines ? {} : {
      createRenderPipelineAsync: (d: GPURenderPipelineDescriptor): Promise<GPURenderPipeline> =>
        options.failCutout && typeof d.label === 'string' && d.label.includes('Cutout')
          ? Promise.reject(new Error('mock: cutout pipeline rejected'))
          : Promise.resolve(createPipeline(d)),
    }),
    createBindGroup: (d: GPUBindGroupDescriptor) => ({ label: d.label ?? '' }),
  };
  let passIndex = -1;
  const resetPasses = (): void => { passIndex = -1; };
  const encoder = {
    beginRenderPass: () => {
      passIndex++;
      const idx = passIndex;
      const record = (fn: string) => (...args: unknown[]) => { calls.push({ pass: idx, fn, args }); };
      return {
        setPipeline: record('setPipeline'),
        setBindGroup: record('setBindGroup'),
        setVertexBuffer: () => undefined,
        setIndexBuffer: () => undefined,
        drawIndexed: () => undefined,
        end: () => undefined,
      } as unknown as GPURenderPassEncoder;
    },
  } as unknown as GPUCommandEncoder;
  const context = { device, writeBuffer: () => undefined, createSampler: () => ({}) } as unknown as Context;
  return { context, encoder, pipelines, layouts, layoutOf, modules, calls, errors, resetPasses };
}

/** 稳定的 opaque 管线桩：BGL0 / BGL1 为固定对象（身份可断言）。 */
function makeOpaquePipeline(): { pipeline: GPURenderPipeline; bgl1: object } {
  const bgl0 = { label: 'Opaque.BGL0' };
  const bgl1 = { label: 'Opaque.BGL1' };
  const pipeline = {
    label: 'OpaquePipeline',
    getBindGroupLayout: (i: number) => (i === 0 ? bgl0 : bgl1),
  } as unknown as GPURenderPipeline;
  return { pipeline, bgl1 };
}

/** caster 桩：Primitive 的 ShadowMap 消费面 + R2 新增的 isAlphaMask / pbrMaterialBindGroup(+Layout) + R1 按需绑定。 */
interface CasterStub {
  show: boolean;
  translucent: boolean;
  boundingSphere: { center: { x: number; y: number; z: number }; radius: number };
  isAlphaMask?: boolean;
  doubleSided?: boolean;
  pbrMaterialBindGroup?: GPUBindGroup | null;
  pbrMaterialBindGroupLayout?: GPUBindGroupLayout | null;
  ensurePbrMaterialBindGroup?: (layout: GPUBindGroupLayout) => GPUBindGroup | null;
  ensureCalls?: GPUBindGroupLayout[];
  draws: number;
  drawShadow(_pass: GPURenderPassEncoder, _shadowCameraGroup: GPUBindGroup): void;
}
function stubCaster(init: Partial<CasterStub> = {}): CasterStub {
  const stub: CasterStub = {
    show: true,
    translucent: false,
    boundingSphere: { center: { x: 0, y: 0, z: 0 }, radius: 10 },
    draws: 0,
    drawShadow: () => undefined,
    ...init,
  };
  stub.drawShadow = () => { stub.draws++; };
  if (init.isAlphaMask === true && !('ensurePbrMaterialBindGroup' in init)) {
    // 默认模拟真实 Primitive.ensurePbrMaterialBindGroup：已有绑定直接返回；没有则按传入 layout
    // 建出并缓存（组 2 绑定 = 1 个独立对象，可断言 setBindGroup(2, …) 的标签 / 身份）。
    stub.ensureCalls = [];
    stub.ensurePbrMaterialBindGroup = (layout: GPUBindGroupLayout): GPUBindGroup | null => {
      stub.ensureCalls!.push(layout);
      if (stub.pbrMaterialBindGroup == null) {
        stub.pbrMaterialBindGroup = { label: 'Primitive.PbrMaterialBG' } as unknown as GPUBindGroup;
        stub.pbrMaterialBindGroupLayout = layout;
      }
      return stub.pbrMaterialBindGroup;
    };
  }
  return stub;
}
const asPrimitive = (c: CasterStub): Primitive => c as unknown as Primitive;

function newShadow(h: Harness, casters: CasterStub[]): ShadowMap {
  const shadow = new ShadowMap(h.context);
  shadow.enabled = true;
  shadow.casterCulling = false;
  for (const c of casters) shadow.addCaster(asPrimitive(c));
  return shadow;
}
const labelOf = (p: unknown): string | undefined => (p as { label?: string } | null)?.label;
const cutoutPipelines = (h: Harness): PipelineRec[] => h.pipelines.filter((p) => (p.label ?? '').includes('Cutout'));
const pipelinesOfPass = (h: Harness, pass: number): string[] =>
  h.calls.filter((c) => c.pass === pass && c.fn === 'setPipeline').map((c) => String(labelOf(c.args[0])));
const bindGroupsOfPass = (h: Harness, pass: number): Array<{ index: unknown; label: string }> =>
  h.calls.filter((c) => c.pass === pass && c.fn === 'setBindGroup')
    .map((c) => ({ index: c.args[0], label: String(labelOf(c.args[1])) }));

/** 让异步管线构建（Promise.all + then / catch）的微任务跑完。 */
const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 0));

/** 清空录制（calls + pass 计数 + caster 绘制计数），让后续 execute 从 pass 0 重新录制。 */
function resetRecording(h: Harness, casters: CasterStub[] = []): void {
  h.calls.length = 0;
  h.resetPasses();
  for (const c of casters) c.draws = 0;
}

/**
 * 跑一帧「构建帧」并等异步裁切管线 resolve；随后重置录制，
 * 让调用方再跑一帧断言「缓存命中后的稳定帧」。
 */
async function warmUpCutout(
  h: Harness,
  shadow: ShadowMap,
  opaque: GPURenderPipeline,
  casters: CasterStub[] = [],
): Promise<void> {
  shadow.execute(h.encoder, () => opaque);
  await settle();
  resetRecording(h, casters);
}

describe('R2 ShadowMap.execute：MASK caster 走裁切管线并绑组 2；其它 caster 不变', () => {
  it('单面 MASK caster：未 resolve 前走主管线；resolve 后建两条裁切管线（back / none）、布局 = [camBGL, opaque BGL1, PbrMaterial BGL]、fragment targets []、顶点槽 pos+uv，下一帧切裁切并绑组 2', async () => {
    const h = makeHarness();
    const opaque = makeOpaquePipeline();
    const pbrBGL = { label: 'PbrMaterialBGL' } as unknown as GPUBindGroupLayout;
    const bg2 = { label: 'Primitive.PbrMaterialBG' } as unknown as GPUBindGroup;
    const caster = stubCaster({ isAlphaMask: true, doubleSided: false, pbrMaterialBindGroup: bg2, pbrMaterialBindGroupLayout: pbrBGL });
    const shadow = newShadow(h, [caster]);
    shadow.setPbrMaterialBGL(pbrBGL);
    // 第 1 帧：createRenderPipelineAsync 未 resolve → 退回普通深度管线（caster 照画、不绑组 2）
    shadow.execute(h.encoder, () => opaque.pipeline);
    expect(caster.draws).toBe(SHADOW_CASCADE_COUNT);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline']);
      expect(bindGroupsOfPass(h, pass).map((b) => b.index)).toEqual([0]);
    }
    await settle();
    resetRecording(h, [caster]);

    // 第 2 帧：解析完成 → 命中缓存，走裁切管线并绑组 2
    shadow.execute(h.encoder, () => opaque.pipeline);
    expect(shadow.debugCastersDrawn).toBe(SHADOW_CASCADE_COUNT);
    expect(caster.draws).toBe(SHADOW_CASCADE_COUNT);

    const cutouts = cutoutPipelines(h);
    expect(cutouts.map((p) => p.label)).toEqual(['Shadow.CascadeDepthCutoutPipeline', 'Shadow.CascadeDepthCutoutDoubleSidedPipeline']);
    const mainLayout = h.layoutOf.get(h.pipelines[0].desc.layout as unknown as object)!;
    for (const rec of cutouts) {
      expect(rec.desc.vertex.entryPoint).toBe(SHADOW_CUTOUT_VERTEX_ENTRY_POINT);
      expect(rec.desc.fragment?.entryPoint).toBe(SHADOW_CUTOUT_FRAGMENT_ENTRY_POINT);
      expect(rec.desc.fragment?.targets).toEqual([]);
      expect(rec.desc.depthStencil).toEqual({ format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' });
      const buffers = rec.desc.vertex.buffers as GPUVertexBufferLayout[];
      expect(buffers).toHaveLength(1);
      expect(buffers[0].arrayStride).toBe(32);
      expect(buffers[0].attributes.map((a) => [a.shaderLocation, a.offset, a.format]))
        .toEqual([[0, 0, 'float32x3'], [2, 24, 'float32x2']]);
      const layout = h.layoutOf.get(rec.desc.layout as unknown as object)!;
      // 组 0 = 本 ShadowMap 的 camBGL（与主管线同一对象）；组 1 = opaque BGL1；组 2 = 注入的 PbrMaterial BGL
      expect(layout.bindGroupLayouts).toHaveLength(3);
      expect(layout.bindGroupLayouts[0]).toBe(mainLayout.bindGroupLayouts[0]);
      expect(layout.bindGroupLayouts[1]).toBe(opaque.bgl1);
      expect(layout.bindGroupLayouts[2]).toBe(pbrBGL);
    }
    expect(cutouts[0].desc.primitive.cullMode).toBe('back');
    expect(cutouts[1].desc.primitive.cullMode).toBe('none');
    // 裁切着色器模块只建一次（两条管线共用）；主管线仍是 legacy depth-only（无 fragment）
    expect(h.modules.filter((m) => m.code === SHADOW_DEPTH_CUTOUT_SHADER)).toHaveLength(1);
    expect(h.pipelines[0].label).toBe('Shadow.CascadeDepthPipeline');
    expect(h.pipelines[0].desc.fragment).toBeUndefined();
    // 每级联：主管线 → 裁切管线（单面 back），绑组 0 再绑组 2 = caster 的 PBR 绑定
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline', 'Shadow.CascadeDepthCutoutPipeline']);
      const groups = bindGroupsOfPass(h, pass);
      expect(groups.map((bg) => bg.index)).toEqual([0, 2]);
      expect(groups[0].label).toBe(`Shadow.CascadeBG${pass}`);
      expect(groups[1].label).toBe('Primitive.PbrMaterialBG');
    }
    expect(h.errors).toEqual([]);
  });

  it('双面 MASK caster 选 cull none 变体', async () => {
    const h = makeHarness();
    const opaque = makeOpaquePipeline();
    const pbrBGL = { label: 'PbrMaterialBGL' } as unknown as GPUBindGroupLayout;
    const caster = stubCaster({ isAlphaMask: true, doubleSided: true, pbrMaterialBindGroup: { label: 'bg' } as unknown as GPUBindGroup, pbrMaterialBindGroupLayout: pbrBGL });
    const shadow = newShadow(h, [caster]);
    shadow.setPbrMaterialBGL(pbrBGL);
    await warmUpCutout(h, shadow, opaque.pipeline, [caster]);
    shadow.execute(h.encoder, () => opaque.pipeline);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline', 'Shadow.CascadeDepthCutoutDoubleSidedPipeline']);
    }
  });

  it('OPAQUE caster（isAlphaMask=false，即使有 PBR 绑定）：不建裁切管线、不绑组 2、只走主管线', () => {
    const h = makeHarness();
    const opaque = makeOpaquePipeline();
    const caster = stubCaster({ isAlphaMask: false, pbrMaterialBindGroup: { label: 'bg' } as unknown as GPUBindGroup, pbrMaterialBindGroupLayout: { label: 'bgl' } as unknown as GPUBindGroupLayout });
    newShadow(h, [caster]).execute(h.encoder, () => opaque.pipeline);
    expect(cutoutPipelines(h)).toHaveLength(0);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline']);
      expect(bindGroupsOfPass(h, pass).map((b) => b.index)).toEqual([0]);
    }
  });

  it('MASK caster 且 ensurePbrMaterialBindGroup 仍返回 null（无 PBR 资源）：退回普通深度管线，不绑组 2、不抛错', () => {
    const h = makeHarness();
    const opaque = makeOpaquePipeline();
    const ensure = vi.fn(() => null);
    const caster = stubCaster({
      isAlphaMask: true, pbrMaterialBindGroup: null, pbrMaterialBindGroupLayout: null,
      ensurePbrMaterialBindGroup: ensure,
    });
    newShadow(h, [caster]).execute(h.encoder, () => opaque.pipeline);
    expect(cutoutPipelines(h)).toHaveLength(0);
    expect(ensure).toHaveBeenCalledTimes(SHADOW_CASCADE_COUNT); // 每级联按需尝试一次
    expect(caster.draws).toBe(SHADOW_CASCADE_COUNT);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline']);
      expect(bindGroupsOfPass(h, pass).map((b) => b.index)).toEqual([0]);
    }
    expect(h.errors).toEqual([]);
  });

  it('从未入镜的 MASK caster（drawPbr 未执行、组 2 绑定为 null）：按需 ensurePbrMaterialBindGroup 建出绑定组，走裁切管线', async () => {
    const h = makeHarness();
    const opaque = makeOpaquePipeline();
    const caster = stubCaster({ isAlphaMask: true, pbrMaterialBindGroup: null, pbrMaterialBindGroupLayout: null });
    const shadow = newShadow(h, [caster]);
    // 第 1 帧：按需建绑定（每 caster 一次；后续级联复用缓存）+ 发起异步裁切管线；未 resolve 前走主管线
    shadow.execute(h.encoder, () => opaque.pipeline);
    expect(caster.ensureCalls).toHaveLength(1);
    const cachedBGL = getPbrMaterialBindGroupLayout(h.context.device);
    expect(caster.ensureCalls![0]).toBe(cachedBGL); // 与 buildPbrPipelines 同源的设备缓存身份
    expect(caster.pbrMaterialBindGroup).not.toBeNull();
    expect(caster.pbrMaterialBindGroupLayout).toBe(cachedBGL);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline']);
    }
    await settle();
    resetRecording(h, [caster]);

    // 第 2 帧：裁切管线就绪 + 按需建出的组 2 绑定
    shadow.execute(h.encoder, () => opaque.pipeline);
    expect(caster.draws).toBe(SHADOW_CASCADE_COUNT);
    expect(cutoutPipelines(h)).toHaveLength(2);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline', 'Shadow.CascadeDepthCutoutPipeline']);
      const groups = bindGroupsOfPass(h, pass);
      expect(groups.map((b) => b.index)).toEqual([0, 2]);
      expect(groups[1].label).toBe('Primitive.PbrMaterialBG');
    }
    expect(h.errors).toEqual([]);
  });

  it('混合序列 [MASK, OPAQUE, MASK]：每级联恢复主管线后再切回裁切；组 2 绑定两次（各用自己的 PBR 绑定）', async () => {
    const h = makeHarness();
    const opaque = makeOpaquePipeline();
    const pbrBGL = { label: 'PbrMaterialBGL' } as unknown as GPUBindGroupLayout;
    const maskA = stubCaster({ isAlphaMask: true, pbrMaterialBindGroup: { label: 'bgA' } as unknown as GPUBindGroup, pbrMaterialBindGroupLayout: pbrBGL });
    const opaqueCaster = stubCaster({ isAlphaMask: false });
    const maskB = stubCaster({ isAlphaMask: true, pbrMaterialBindGroup: { label: 'bgB' } as unknown as GPUBindGroup, pbrMaterialBindGroupLayout: pbrBGL });
    const shadow = newShadow(h, [maskA, opaqueCaster, maskB]);
    shadow.setPbrMaterialBGL(pbrBGL);
    await warmUpCutout(h, shadow, opaque.pipeline, [maskA, opaqueCaster, maskB]);
    shadow.execute(h.encoder, () => opaque.pipeline);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual([
        'Shadow.CascadeDepthPipeline',
        'Shadow.CascadeDepthCutoutPipeline',
        'Shadow.CascadeDepthPipeline',
        'Shadow.CascadeDepthCutoutPipeline',
      ]);
      expect(bindGroupsOfPass(h, pass).filter((b) => b.index === 2).map((b) => b.label)).toEqual(['bgA', 'bgB']);
    }
  });
});

describe('R2 setPbrMaterialBGL 幂等 / 换身份重建 / 设备缓存身份 / 异步构建失败闸', () => {
  it('同一 BGL 重复下发 → 不重建裁切管线；换对象 → 下一帧按新身份重建', async () => {
    const h = makeHarness();
    const opaque = makeOpaquePipeline();
    const a = { label: 'A' } as unknown as GPUBindGroupLayout;
    const b = { label: 'B' } as unknown as GPUBindGroupLayout;
    const caster = stubCaster({ isAlphaMask: true, pbrMaterialBindGroup: { label: 'bg' } as unknown as GPUBindGroup, pbrMaterialBindGroupLayout: a });
    const shadow = newShadow(h, [caster]);
    shadow.setPbrMaterialBGL(a);
    shadow.execute(h.encoder, () => opaque.pipeline);
    await settle();
    expect(cutoutPipelines(h)).toHaveLength(2);
    // 幂等：同对象再下发 + 再执行一帧 → 不新增管线
    shadow.setPbrMaterialBGL(a);
    shadow.execute(h.encoder, () => opaque.pipeline);
    await settle();
    expect(cutoutPipelines(h)).toHaveLength(2);
    // 换对象 → 作废旧裁切管线，重新异步构建 2 条，组 2 身份 = 新对象
    shadow.setPbrMaterialBGL(b);
    shadow.execute(h.encoder, () => opaque.pipeline);
    await settle();
    expect(cutoutPipelines(h)).toHaveLength(4);
    for (const rec of cutoutPipelines(h).slice(2)) {
      expect(h.layoutOf.get(rec.desc.layout as unknown as object)!.bindGroupLayouts[2]).toBe(b);
    }
    // 新管线解析后的下一帧切到裁切管线
    resetRecording(h);
    shadow.execute(h.encoder, () => opaque.pipeline);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline', 'Shadow.CascadeDepthCutoutPipeline']);
    }
  });

  it('未注入 BGL 的 MASK caster：按设备缓存身份建管线（与 buildPbrPipelines 同源 getPbrMaterialBindGroupLayout）', async () => {
    const h = makeHarness();
    const opaque = makeOpaquePipeline();
    const caster = stubCaster({ isAlphaMask: true, pbrMaterialBindGroup: { label: 'bg' } as unknown as GPUBindGroup, pbrMaterialBindGroupLayout: null });
    const shadow = newShadow(h, [caster]);
    await warmUpCutout(h, shadow, opaque.pipeline);
    expect(cutoutPipelines(h)).toHaveLength(2);
    const cached = getPbrMaterialBindGroupLayout(h.context.device);
    expect(cached).toBeDefined();
    for (const rec of cutoutPipelines(h)) {
      expect(h.layoutOf.get(rec.desc.layout as unknown as object)!.bindGroupLayouts[2]).toBe(cached);
    }
    // 同设备恒返回同一对象（身份复用）
    expect(getPbrMaterialBindGroupLayout(h.context.device)).toBe(cached);
    // 解析后的下一帧真的切到裁切管线（不是永久退回主管线）
    shadow.execute(h.encoder, () => opaque.pipeline);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline', 'Shadow.CascadeDepthCutoutPipeline']);
    }
  });

  it('裁切管线异步构建 reject：记录一次 console.error、退回普通深度管线（caster 照画）、后续帧不再重试', async () => {
    const h = makeHarness({ failCutout: true });
    const opaque = makeOpaquePipeline();
    const caster = stubCaster({ isAlphaMask: true, pbrMaterialBindGroup: { label: 'bg' } as unknown as GPUBindGroup, pbrMaterialBindGroupLayout: { label: 'bgl' } as unknown as GPUBindGroupLayout });
    const shadow = newShadow(h, [caster]);
    shadow.execute(h.encoder, () => opaque.pipeline);
    await settle(); // Promise reject 到账 → 失败闸
    expect(caster.draws).toBe(SHADOW_CASCADE_COUNT);
    expect(h.errors.length).toBe(1);
    expect(h.errors[0]).toContain('alpha-cutout');
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline']);
    }
    // 第二帧：不再重试（不新增 shader module / 管线），也不重复报错
    const modulesBefore = h.modules.length;
    resetRecording(h);
    shadow.execute(h.encoder, () => opaque.pipeline);
    await settle();
    expect(h.modules.length).toBe(modulesBefore);
    expect(h.errors.length).toBe(1);
    expect(cutoutPipelines(h)).toHaveLength(0);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline']);
    }
    expect(caster.draws).toBe(SHADOW_CASCADE_COUNT * 2);
  });

  it('旧桩设备缺 createRenderPipelineAsync：同步 fallback 保留兼容（首帧即切裁切管线）', () => {
    const h = makeHarness({ syncPipelines: true });
    const opaque = makeOpaquePipeline();
    const pbrBGL = { label: 'PbrMaterialBGL' } as unknown as GPUBindGroupLayout;
    const caster = stubCaster({ isAlphaMask: true, pbrMaterialBindGroup: { label: 'bg' } as unknown as GPUBindGroup, pbrMaterialBindGroupLayout: pbrBGL });
    const shadow = newShadow(h, [caster]);
    shadow.setPbrMaterialBGL(pbrBGL);
    shadow.execute(h.encoder, () => opaque.pipeline);
    expect(cutoutPipelines(h)).toHaveLength(2);
    for (let pass = 0; pass < SHADOW_CASCADE_COUNT; pass++) {
      expect(pipelinesOfPass(h, pass)).toEqual(['Shadow.CascadeDepthPipeline', 'Shadow.CascadeDepthCutoutPipeline']);
    }
  });
});
