import { beforeAll, describe, expect, it, vi } from 'vitest';
import {
  GBUFFER_PBR_ENTRY_POINT,
  GBUFFER_PBR_NO_TANGENT_VERTEX_ENTRY_POINT,
  GBUFFER_PBR_SHADER,
  GBUFFER_PBR_VERTEX_ENTRY_POINT,
  GBUFFER_SHADER,
  PBR_FLAG_ALPHA_MASK,
  PBR_FLAG_EMISSIVE_TEXTURE,
  PBR_FLAG_MR_TEXTURE,
  PBR_FLAG_NORMAL_TEXTURE,
  PBR_FLAG_OCCLUSION_TEXTURE,
  PBR_MATERIAL_GROUP2_BINDINGS,
  PBR_MATERIAL_OFFSETS,
  PBR_MATERIAL_UBO_SIZE,
} from '../../src/shaders/GBufferShader';
import {
  Primitive,
  PrimitiveCollection,
  buildGlobePipeline,
  buildOpaquePipeline,
  buildPbrPipelines,
  buildTerrainPipelines,
  buildUnlitPipeline,
  selectPbrPipeline,
  type PbrPipelines,
} from '../../src/scene/Primitive';
import { GBUFFER_ATTACHMENT_COUNT, GBufferPass } from '../../src/scene/passes/GBufferPass';
import { Color } from '../../src/math/Color';
import type { Context } from '../../src/renderer/Context';
import {
  LAYOUT_RULES,
  blankWgslComments,
  collectWgslDefs,
  layoutStruct,
  structDef,
} from '../shaders/wgslUniformLayout';

/**
 * G-Buffer 材质通道（材质与色彩 PBR 改造 W1 · T3）—— node 无 WebGPU，记录型桩 device：
 *  1. legacy 五条管线（opaque / unlit / globe / terrain lit / unlit）颜色目标 5 个，target 3 / 4
 *     `writeMask: 0`（旧管线零额外带宽）；PBR 四变体全开；
 *  2. GBufferPass 恒建 5 色 + 深度、material / emissive 带 COPY_SRC、清空 (0,0,0,0)；
 *  3. `prim.isPbr` 选管线（记录型 pass）；PBR 管线按 hasPbr 惰性建、只建一次；
 *  4. GBUFFER_SHADER 不含 PBR 入口（旧模块逐字节不变）；vs_pbr 与 vs_main 三条 RTC 裁剪分支逐字相同；
 *  5. PbrMaterial 64 B 布局经 wgslUniformLayout 对账（两种 vec2 对齐规则）；
 *  6. Primitive：isPbr / doubleSided / hasTangents、PBR 材质 UBO 打包（因子缺省 = glTF 规范、位标志）、
 *     drawPbr 绑组 0/1/2 + 切线顶点槽、PrimitiveCollection.hasPbr。
 */

const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;

interface PipelineRec { label: string | undefined; desc: GPURenderPipelineDescriptor }
interface BglRec { label: string | undefined; entries: GPUBindGroupLayoutEntry[] }
interface LayoutRec { label: string | undefined; bindGroupLayouts: BglRec[] }
interface BgRec { label: string | undefined; layout: unknown; entries: GPUBindGroupEntry[] }
interface BufferRec { label: string; size: number; destroyed: boolean; destroy: ReturnType<typeof vi.fn> }
interface TextureRec { label: string | undefined; format: GPUTextureFormat; usage: number; views: { label: string | undefined }[] }
interface WriteRec { label: string; f32: Float32Array }

function makeHarness() {
  const h = {
    pipelines: [] as PipelineRec[],
    bgls: [] as BglRec[],
    layouts: [] as LayoutRec[],
    bindGroups: [] as BgRec[],
    buffers: [] as BufferRec[],
    textures: [] as TextureRec[],
    writes: [] as WriteRec[],
    modules: [] as { code: string; label: string | undefined }[],
    writeTextures: [] as { label: string; bytes: Uint8Array }[],
    samplers: [] as GPUSamplerDescriptor[],
  };
  const bgl = (d: GPUBindGroupLayoutDescriptor): BglRec => {
    const rec: BglRec = { label: d.label, entries: d.entries };
    h.bgls.push(rec);
    return rec as unknown as GPUBindGroupLayout;
  };
  const device = {
    createShaderModule: (d: GPUShaderModuleDescriptor) => {
      h.modules.push({ code: d.code as string, label: d.label });
      return { label: d.label };
    },
    createBindGroupLayout: bgl,
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor): GPUPipelineLayout => {
      const rec: LayoutRec = { label: d.label, bindGroupLayouts: d.bindGroupLayouts as BglRec[] };
      h.layouts.push(rec);
      return {
        label: d.label,
        bindGroupLayouts: rec.bindGroupLayouts,
        getBindGroupLayout: (i: number) => rec.bindGroupLayouts[i],
      } as unknown as GPUPipelineLayout;
    },
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      const rec: PipelineRec = { label: d.label, desc: d };
      h.pipelines.push(rec);
      const layouts = ((d.layout as unknown as LayoutRec).bindGroupLayouts) as BglRec[];
      return { label: d.label, getBindGroupLayout: (i: number) => layouts[i] } as unknown as GPURenderPipeline;
    },
    createBindGroup: (d: GPUBindGroupDescriptor) => {
      const rec: BgRec = { label: d.label, layout: d.layout, entries: d.entries };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    createBuffer: (d: GPUBufferDescriptor) => {
      const b: BufferRec = { label: d.label ?? '', size: d.size, destroyed: false, destroy: vi.fn(() => { b.destroyed = true; }) };
      h.buffers.push(b);
      return b as unknown as GPUBuffer;
    },
    createTexture: (d: GPUTextureDescriptor) => {
      const rec: TextureRec = { label: d.label, format: d.format, usage: d.usage ?? 0, views: [] };
      h.textures.push(rec);
      return {
        label: d.label,
        createView: (v?: GPUTextureViewDescriptor) => {
          const view = { label: v?.label ?? `${d.label}.View` };
          rec.views.push(view);
          return view;
        },
        destroy: vi.fn(),
      } as unknown as GPUTexture;
    },
    createSampler: (d: GPUSamplerDescriptor) => {
      h.samplers.push(d);
      return { label: d.label };
    },
    queue: {
      writeBuffer: vi.fn((buffer: { label?: string }, _offset: number, data: BufferSource) => {
        h.writes.push({ label: buffer?.label ?? '', f32: new Float32Array(data as Float32Array) });
      }),
      writeTexture: vi.fn((dst: { texture?: { label?: string } }, data: BufferSource) => {
        h.writeTextures.push({ label: dst.texture?.label ?? '', bytes: new Uint8Array(data as Uint8Array) });
      }),
      submit: vi.fn(),
    },
  };
  const writeBuffer = vi.fn((buffer: { label?: string }, _offset: number, data: BufferSource) => {
    h.writes.push({ label: buffer?.label ?? '', f32: new Float32Array(data as Float32Array) });
  });
  const ctx = { device, writeBuffer, createSampler: () => ({}), preferredFormat: 'bgra8unorm' } as unknown as Context;
  return { h, ctx };
}

function fragmentTargets(rec: PipelineRec): GPUColorTargetState[] {
  return (rec.desc.fragment as GPUFragmentState).targets as GPUColorTargetState[];
}

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { TEXTURE_BINDING: 0x100, STORAGE_BINDING: 0x80, COPY_DST: 0x08, COPY_SRC: 0x02, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: STAGE_VERTEX, FRAGMENT: STAGE_FRAGMENT, COMPUTE: 4 };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40, COPY_DST: 0x08, COPY_SRC: 0x04 };
});

// ── 1. 管线颜色目标表 ─────────────────────────────────────────────────────────

describe('G-Buffer 管线颜色目标：legacy 五条 writeMask: 0、PBR 四变体全开', () => {
  it('opaque / unlit / globe / terrain lit / terrain unlit：5 个目标，前 3 同旧，3 / 4 = rgba8unorm + writeMask 0', () => {
    const { h, ctx } = makeHarness();
    const opaque = buildOpaquePipeline(ctx, 'depth32float');
    const legacy = [
      h.pipelines[0],
      ...(() => { buildUnlitPipeline(ctx, 'depth32float', opaque); return [h.pipelines[1]]; })(),
      ...(() => { buildGlobePipeline(ctx, 'depth32float', opaque); return [h.pipelines[2]]; })(),
    ];
    const terrain = buildTerrainPipelines(ctx, 'depth32float', opaque);
    legacy.push(h.pipelines[3], h.pipelines[4]);
    expect(terrain.lit).toBeDefined();
    expect(h.pipelines).toHaveLength(5);
    for (const rec of legacy) {
      const targets = fragmentTargets(rec);
      expect(targets, rec.label).toHaveLength(GBUFFER_ATTACHMENT_COUNT);
      expect(targets[0]).toEqual({ format: 'rgba8unorm' });
      expect(targets[1]).toEqual({ format: 'rgba16float' });
      expect(targets[2]).toEqual({ format: 'rgba32float' });
      expect(targets[3]).toEqual({ format: 'rgba8unorm', writeMask: 0 });
      expect(targets[4]).toEqual({ format: 'rgba8unorm', writeMask: 0 });
    }
    // 旧管线的布局仍是 2 组（地形 3 组）：PBR 材质组不进 legacy 管线
    expect(h.layouts[0].bindGroupLayouts).toHaveLength(2);
    expect(h.layouts[3].bindGroupLayouts).toHaveLength(3);
  });

  it('PBR 四变体：目标 5 个全开（无 writeMask 覆盖）、单面 back / 双面 none、带切线走 vs_pbr / 无切线走 vs_pbr_notangent、fs_pbr、组 2 = UBO + 4 贴图', () => {
    const { h, ctx } = makeHarness();
    const opaque = buildOpaquePipeline(ctx, 'depth32float');
    const pbr = buildPbrPipelines(ctx, 'depth32float', opaque);
    expect(h.modules.map((m) => m.label)).toEqual(['GBufferShader', 'GBufferPbrShader']);
    expect(h.modules[1].code).toBe(GBUFFER_PBR_SHADER);
    expect(GBUFFER_PBR_NO_TANGENT_VERTEX_ENTRY_POINT).toBe('vs_pbr_notangent');
    const all = [pbr.singleSided.tangents, pbr.singleSided.noTangents, pbr.doubleSided.tangents, pbr.doubleSided.noTangents];
    const labels = h.pipelines.slice(1).map((p) => p.label);
    expect(labels).toEqual(['PbrPipeline', 'PbrPipelineNoTangents', 'PbrDoubleSidedPipeline', 'PbrDoubleSidedPipelineNoTangents']);
    const culls: string[] = [];
    const slotCounts: number[] = [];
    const entries: string[] = [];
    for (const [i, pipeline] of all.entries()) {
      const rec = h.pipelines[1 + i];
      const targets = fragmentTargets(rec);
      expect(targets).toHaveLength(GBUFFER_ATTACHMENT_COUNT);
      expect(targets.map((t) => t.format)).toEqual(['rgba8unorm', 'rgba16float', 'rgba32float', 'rgba8unorm', 'rgba8unorm']);
      for (const t of targets) expect(t.writeMask, `${rec.label} 全开`).toBeUndefined();
      expect((rec.desc.fragment as GPUFragmentState).entryPoint).toBe(GBUFFER_PBR_ENTRY_POINT);
      culls.push(rec.desc.primitive.cullMode as string);
      const buffers = rec.desc.vertex.buffers as GPUVertexBufferLayout[];
      slotCounts.push(buffers.length);
      // 顶点入口必须与 VertexState 配套：只有槽 0 的变体用不含 @location(3) 的 vs_pbr_notangent
      //（WebGPU 校验：入口用到的 location 未在 buffers 提供 → CreateRenderPipeline 报错）
      const expectedEntry = buffers.length === 2 ? GBUFFER_PBR_VERTEX_ENTRY_POINT : GBUFFER_PBR_NO_TANGENT_VERTEX_ENTRY_POINT;
      expect(rec.desc.vertex.entryPoint, rec.label).toBe(expectedEntry);
      entries.push(rec.desc.vertex.entryPoint as string);
      expect(buffers[0].arrayStride).toBe(32);
      expect(buffers[0].attributes.map((a) => a.shaderLocation)).toEqual([0, 1, 2]);
      if (buffers.length === 2) {
        expect(buffers[1]).toEqual({
          arrayStride: 16,
          attributes: [{ shaderLocation: 3, offset: 0, format: 'float32x4' }],
        });
      }
      const layout = rec.desc.layout as unknown as LayoutRec;
      expect(layout.bindGroupLayouts).toHaveLength(3);
      expect(layout.bindGroupLayouts[0]).toBe(h.layouts[0].bindGroupLayouts[0]);  // 与 opaque 同身份（组 0）
      expect(layout.bindGroupLayouts[1]).toBe(h.layouts[0].bindGroupLayouts[1]);  // 与 opaque 同身份（组 1）
      expect(layout.bindGroupLayouts[2]).toBe(pbr.materialBindGroupLayout);
      expect(pipeline).toBeDefined();
    }
    expect(culls).toEqual(['back', 'back', 'none', 'none']);
    expect(slotCounts).toEqual([2, 1, 2, 1]);
    expect(entries).toEqual(['vs_pbr', 'vs_pbr_notangent', 'vs_pbr', 'vs_pbr_notangent']);
    const G2 = PBR_MATERIAL_GROUP2_BINDINGS;
    expect(h.bgls.find((b) => b.label === 'GBuffer.PbrMaterialBGL2')!.entries).toEqual([
      { binding: G2.materialUbo, visibility: STAGE_FRAGMENT, buffer: { type: 'uniform' } },
      { binding: G2.metallicRoughnessTexture, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
      { binding: G2.normalTexture, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
      { binding: G2.occlusionTexture, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
      { binding: G2.emissiveTexture, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
    ]);
    expect([G2.materialUbo, G2.metallicRoughnessTexture, G2.normalTexture, G2.occlusionTexture, G2.emissiveTexture])
      .toEqual([0, 1, 2, 3, 4]);
  });

  it('selectPbrPipeline：双面 × 切线 → 四条管线一一对应', () => {
    const { ctx } = makeHarness();
    const opaque = buildOpaquePipeline(ctx, 'depth32float');
    const pbr = buildPbrPipelines(ctx, 'depth32float', opaque);
    expect(selectPbrPipeline(pbr, false, false)).toBe(pbr.singleSided.noTangents);
    expect(selectPbrPipeline(pbr, false, true)).toBe(pbr.singleSided.tangents);
    expect(selectPbrPipeline(pbr, true, false)).toBe(pbr.doubleSided.noTangents);
    expect(selectPbrPipeline(pbr, true, true)).toBe(pbr.doubleSided.tangents);
  });
});

// ── 2. 着色器文本：旧模块零改动 + vs_pbr 裁剪分支逐字相同 + 布局 ──────────────

describe('GBUFFER_PBR_SHADER 文本契约', () => {
  it('旧 GBUFFER_SHADER 不含任何 PBR 入口（vs_pbr / fs_pbr / front_facing / PbrMaterial）', () => {
    expect(GBUFFER_SHADER).not.toContain('vs_pbr');
    expect(GBUFFER_SHADER).not.toContain('fs_pbr');
    expect(GBUFFER_SHADER).not.toContain('front_facing');
    expect(GBUFFER_SHADER).not.toContain('PbrMaterial');
    expect(GBUFFER_SHADER.match(/@vertex/g)).toHaveLength(1);
    const code = GBUFFER_SHADER.split('\n').filter((l) => !l.trimStart().startsWith('//')).join('\n');
    expect(code.split('out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));').length - 1).toBe(5);
  });

  it('vs_pbr / vs_pbr_notangent 与 vs_main 三条 RTC 裁剪分支 + 地表深度偏置逐字相同', () => {
    const clipOf = (src: string, fn: string): string => {
      const fnStart = src.indexOf(`fn ${fn}(`);
      expect(fnStart, `${fn} 入口`).toBeGreaterThan(0);
      const start = src.indexOf('  let worldPos4  = model.modelMatrix', fnStart);
      const endMarker = '  out.clipPosition = groundDepthBiasClip(out.clipPosition, camera.nearFar.x, camera.nearFar.y, model.originLo.w > 0.5);';
      const end = src.indexOf(endMarker, start);
      expect(start, `${fn} 裁剪起点`).toBeGreaterThan(0);
      expect(end, `${fn} 裁剪终点`).toBeGreaterThan(start);
      return src.slice(start, end + endMarker.length);
    };
    const mainClip = clipOf(GBUFFER_SHADER, 'vs_main');
    const pbrClip = clipOf(GBUFFER_PBR_SHADER, 'vs_pbr');
    const noTanClip = clipOf(GBUFFER_PBR_SHADER, 'vs_pbr_notangent');
    expect(pbrClip).toBe(mainClip);
    expect(noTanClip).toBe(mainClip);
    for (const branch of ['if (model.originHi.w > 1.5) {', '} else if (model.originHi.w > 0.5) {', 'let pRelEye = worldPos4.xyz - camera.camHi.xyz - camera.camLo.xyz;']) {
      expect(pbrClip).toContain(branch);
      expect(noTanClip).toContain(branch);
    }
    expect(mainClip).toContain('out.groundBiasDelta = select(0.0, groundDepthBiasStdWgsl(out.clipPosition.w, camera.nearFar.x, camera.nearFar.y), model.originLo.w > 0.5);');
  });

  it('无切线顶点入口：输入结构不含 @location(3)、worldTangent 写占位；vs_pbr 仍声明 @location(3)', () => {
    const src = blankWgslComments(GBUFFER_PBR_SHADER);
    const structOf = (name: string): string => {
      const start = src.indexOf(`struct ${name} {`);
      expect(start, `${name} 存在`).toBeGreaterThan(0);
      return src.slice(start, src.indexOf('}', start) + 1);
    };
    const withTan = structOf('PbrVertexInput');
    const noTan = structOf('PbrVertexInputNoTangent');
    expect(withTan).toContain('@location(3) tangent  : vec4<f32>,');
    expect(noTan).not.toContain('@location(3)');
    expect(noTan).not.toContain('tangent');
    for (const loc of ['@location(0) position', '@location(1) normal', '@location(2) uv']) {
      expect(noTan).toContain(loc);
      expect(withTan).toContain(loc);
    }
    // 无切线入口：同输出结构、worldTangent 占位 (0,0,0,1)
    const noTanFn = src.slice(src.indexOf('fn vs_pbr_notangent('));
    expect(noTanFn).toContain('fn vs_pbr_notangent(in: PbrVertexInputNoTangent) -> PbrVertexOutput');
    expect(noTanFn).toContain('out.worldTangent = vec4<f32>(0.0, 0.0, 0.0, 1.0);');
    // 带切线入口仍读 in.tangent
    expect(src.slice(src.indexOf('fn vs_pbr('))).toContain('(model.normalMatrix * vec4<f32>(in.tangent.xyz, 0.0)).xyz, in.tangent.w');
    // 两个顶点入口（@vertex 恰 2 个）+ 一个片元入口
    expect(src.match(/@vertex/g)).toHaveLength(2);
    expect(src.match(/@fragment/g)).toHaveLength(1);
  });

  it('fs_pbr：组 2 = PbrMaterial UBO + 4 贴图；front_facing 翻 N/T；MASK discard 在全部 textureSample 之后；5 个输出', () => {
    const src = blankWgslComments(GBUFFER_PBR_SHADER);
    expect(src).toContain(`@group(2) @binding(${PBR_MATERIAL_GROUP2_BINDINGS.materialUbo}) var<uniform> pbrMaterial : PbrMaterial;`);
    expect(src).toContain(`@group(2) @binding(${PBR_MATERIAL_GROUP2_BINDINGS.metallicRoughnessTexture}) var pbrMetallicRoughnessTexture : texture_2d<f32>;`);
    expect(src).toContain(`@group(2) @binding(${PBR_MATERIAL_GROUP2_BINDINGS.normalTexture}) var pbrNormalTexture : texture_2d<f32>;`);
    expect(src).toContain(`@group(2) @binding(${PBR_MATERIAL_GROUP2_BINDINGS.occlusionTexture}) var pbrOcclusionTexture : texture_2d<f32>;`);
    expect(src).toContain(`@group(2) @binding(${PBR_MATERIAL_GROUP2_BINDINGS.emissiveTexture}) var pbrEmissiveTexture : texture_2d<f32>;`);
    expect(src).toContain('fn fs_pbr(in: PbrVertexOutput, @builtin(front_facing) frontFacing: bool) -> PbrGBufferOutput');
    expect(src).toContain('if (!frontFacing) {');
    expect(src).toContain('nWorld = -nWorld;');
    expect(src).toContain('tWorld = -tWorld;');
    // NaN 安全：pow 前钳负、TBN 退化回退、双面翻转后仍归一化
    expect(src).toContain('let cl = max(c, vec3<f32>(0.0));');
    expect(src).toContain('abs(nWorld.y) < 0.9');
    // MASK discard 在全部 textureSample 之后（导数内建只在无条件流里用）
    const lastSample = src.lastIndexOf('textureSample(');
    const discardAt = src.indexOf('discard;');
    expect(lastSample).toBeGreaterThan(0);
    expect(discardAt).toBeGreaterThan(lastSample);
    expect(src).toContain('if ((flags & PBR_FLAG_ALPHA_MASK) != 0u)');
    // 5 个输出：albedo / normal / worldPos / material / emissive
    for (const loc of ['@location(0) albedo', '@location(1) normal', '@location(2) worldPos', '@location(3) material', '@location(4) emissive']) {
      expect(src).toContain(loc);
    }
    expect(src).toContain('out.material = vec4<f32>(mr.x, mr.y, ao, PBR_SHADING_MODEL_ID / 255.0);');
    expect(src).toContain('out.normal   = vec4<f32>(normal, 1.0);');
    expect(src).toContain('gbufGroundBiasW(in.groundBiasDelta)');
    // glTF 语义：emissive = emissiveFactor × (emissiveTexture ?? 1)——无贴图时初值 1（不是 0，
    // 否则只有 emissiveFactor 的材质自发光恒为 0）；有贴图时覆盖为采样值，再乘因子。
    expect(src).toContain('var emissiveLinear = vec3<f32>(1.0);');
    expect(src).not.toContain('var emissiveLinear = vec3<f32>(0.0);');
    const emInit = src.indexOf('var emissiveLinear = vec3<f32>(1.0);');
    const emSample = src.indexOf('emissiveLinear = srgbToLinear(textureSample(pbrEmissiveTexture');
    const emFactor = src.indexOf('emissiveLinear = emissiveLinear * pbrMaterial.emissiveFactor.rgb;');
    expect(emInit).toBeGreaterThan(0);
    expect(emSample).toBeGreaterThan(emInit);
    expect(emFactor).toBeGreaterThan(emSample);
  });

  it('分组的 @group 号 ≤ 2（3 组 ≤ 4）；片元采样纹理 5 张 ≤ 16', () => {
    const maxGroup = Math.max(...[...GBUFFER_PBR_SHADER.matchAll(/@group\((\d+)\)/g)].map((m) => Number(m[1])));
    expect(maxGroup).toBe(2);
    const textures = [...blankWgslComments(GBUFFER_PBR_SHADER).matchAll(/var \w+ : texture_2d<f32>;/g)];
    expect(textures).toHaveLength(5);
  });

  it('PbrMaterial 64 B 布局：两种 vec2 对齐规则下成员偏移 0 / 16 / 32 / 48，大小 = PBR_MATERIAL_UBO_SIZE', () => {
    const defs = collectWgslDefs(blankWgslComments(GBUFFER_PBR_SHADER));
    const def = structDef(defs, 'PbrMaterial');
    expect(def.members.map((m) => m.name)).toEqual(['baseColorFactor', 'params0', 'emissiveFactor', 'params1']);
    for (const rule of LAYOUT_RULES) {
      const layout = layoutStruct(def, defs, rule);
      expect(layout.offsets, rule).toEqual({ baseColorFactor: 0, params0: 16, emissiveFactor: 32, params1: 48 });
      expect(layout.size, rule).toBe(PBR_MATERIAL_UBO_SIZE);
    }
    expect(PBR_MATERIAL_UBO_SIZE).toBe(64);
    expect(PBR_MATERIAL_OFFSETS).toEqual({ baseColorFactor: 0, params0: 16, emissiveFactor: 32, params1: 48 });
    expect([PBR_FLAG_MR_TEXTURE, PBR_FLAG_NORMAL_TEXTURE, PBR_FLAG_OCCLUSION_TEXTURE, PBR_FLAG_EMISSIVE_TEXTURE, PBR_FLAG_ALPHA_MASK])
      .toEqual([1, 2, 4, 8, 16]);
  });
});

// ── 3. Primitive：PBR 材质 UBO / 绑定组 / 顶点槽 / hasPbr ────────────────────

const QUAD_VERTS = new Float32Array([
  0, 0, 0,  0, 0, 1,  0, 0,
  1, 0, 0,  0, 0, 1,  1, 0,
  1, 1, 0,  0, 0, 1,  1, 1,
  0, 1, 0,  0, 0, 1,  0, 1,
]);
const QUAD_IDX = new Uint32Array([0, 1, 2, 0, 2, 3]);
const QUAD_TANGENTS = new Float32Array(4 * 4).fill(1);
const fakeTexture = (label: string): GPUTexture =>
  ({ label, createView: () => ({ label: `${label}.view` }), destroy: vi.fn() }) as unknown as GPUTexture;

function lastPbrWrite(h: ReturnType<typeof makeHarness>): number[] {
  const list = h.writes.filter((w) => w.label === 'Primitive.PbrMaterialUBO');
  return Array.from(list[list.length - 1].f32);
}

describe('Primitive：PBR 材质 UBO 打包与绑定', () => {
  it('pbr: {} → isPbr、glTF 规范缺省（metallic 1 / roughness 1 / occlusion 1 / normalScale 1 / cutoff 0.5）、flags 0', () => {
    const { h, ctx } = makeHarness();
    const prim = new Primitive(ctx, {
      vertices: QUAD_VERTS, indices: QUAD_IDX,
      color: new Color(0.5, 0.25, 0.125, 1.0),
      pbr: {},
    });
    expect(prim.isPbr).toBe(true);
    expect(prim.doubleSided).toBe(false);
    expect(prim.hasTangents).toBe(false);
    expect(h.buffers.find((b) => b.label === 'Primitive.PbrMaterialUBO')!.size).toBe(PBR_MATERIAL_UBO_SIZE);
    expect(h.textures.some((t) => t.label === 'Primitive.PbrPlaceholder')).toBe(true);
    expect(h.buffers.some((b) => b.label === 'Primitive.TangentVBO')).toBe(false);
    expect(lastPbrWrite(h)).toEqual(Array.from(new Float32Array([
      0.5, 0.25, 0.125, 1.0,
      1, 1, 1, 1,
      0, 0, 0, 0,
      0.5, 0, 0, 0,
    ])));
  });

  it('无 baseColor 贴图的 PBR 图元：默认 1×1 纹理写白、基色因子只在 UBO（不乘两次）；legacy 默认纹理仍写 _color', () => {
    const { h, ctx } = makeHarness();
    const baseTexelWrites = () => h.writeTextures.filter((w) => w.label === 'Primitive.BaseColor').map((w) => Array.from(w.bytes));
    const legacy = new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, color: new Color(0.72, 0.5, 0.25, 1) });
    expect(baseTexelWrites()).toEqual([[Math.round(0.72 * 255), Math.round(0.5 * 255), Math.round(0.25 * 255), 255]]);
    const before = h.writeTextures.length;
    legacy.color = new Color(1, 0, 0, 1);   // legacy：改色 = 刷新默认纹理 texel
    expect(h.writeTextures.length).toBe(before + 1);
    expect(baseTexelWrites()[1]).toEqual([255, 0, 0, 255]);

    const pbr = new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, color: new Color(0.72, 0.5, 0.25, 1), pbr: {} });
    expect(baseTexelWrites().pop()).toEqual([255, 255, 255, 255]);             // PBR 默认纹理 = 白
    expect(lastPbrWrite(h).slice(0, 4)).toEqual(Array.from(new Float32Array([0.72, 0.5, 0.25, 1])));  // 因子在 UBO
    const texWritesBefore = h.writeTextures.length;
    const uboWritesBefore = h.writes.filter((w) => w.label === 'Primitive.PbrMaterialUBO').length;
    pbr.color = new Color(0.2, 0.4, 0.6, 1);                                       // PBR 改色 = 只重传 UBO
    expect(h.writeTextures.length).toBe(texWritesBefore);
    expect(h.writes.filter((w) => w.label === 'Primitive.PbrMaterialUBO').length).toBe(uboWritesBefore + 1);
    expect(lastPbrWrite(h).slice(0, 4)).toEqual(Array.from(new Float32Array([0.2, 0.4, 0.6, 1])));
  });

  it('tangents 长度 ≠ 顶点数 × 4：warn 一次并忽略（无切线管线、不建 TangentVBO）；长度正确才建', () => {
    const { h, ctx } = makeHarness();
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      // 4 个顶点需要 16 float；给 12 → 忽略
      const bad = new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, pbr: {}, tangents: new Float32Array(12) });
      expect(bad.isPbr).toBe(true);
      expect(bad.hasTangents).toBe(false);
      expect(h.buffers.some((b) => b.label === 'Primitive.TangentVBO')).toBe(false);
      expect(warn).toHaveBeenCalledTimes(1);
      expect(String(warn.mock.calls[0][0])).toContain('tangents');
      // 长度正确（16 float）→ 建缓冲
      const ok = new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, pbr: {}, tangents: new Float32Array(16) });
      expect(ok.hasTangents).toBe(true);
      expect(h.buffers.filter((b) => b.label === 'Primitive.TangentVBO')).toHaveLength(1);
      expect(warn).toHaveBeenCalledTimes(1);
      // 非 PBR 图元：tangents 静默忽略（不 warn、不建缓冲）
      const legacy = new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, tangents: new Float32Array(12) });
      expect(legacy.hasTangents).toBe(false);
      expect(warn).toHaveBeenCalledTimes(1);
    } finally {
      warn.mockRestore();
    }
  });

  it('全字段：因子 / 自发光 / 位标志（四张贴图 + MASK = 31）/ 双面 / 切线缓冲 / baseColorFactor 优先', () => {
    const { h, ctx } = makeHarness();
    const prim = new Primitive(ctx, {
      vertices: QUAD_VERTS, indices: QUAD_IDX,
      color: new Color(0, 0, 0, 1), // baseColorFactor 优先
      pbr: {
        baseColorFactor: [0.2, 0.4, 0.6, 0.8],
        metallicFactor: 0.3, roughnessFactor: 0.7, occlusionStrength: 0.8, normalScale: 0.5,
        emissiveFactor: [1, 0.5, 0],
        alphaCutoff: 0.25, doubleSided: true,
        metallicRoughnessTexture: fakeTexture('mr'),
        normalTexture: fakeTexture('nrm'),
        occlusionTexture: fakeTexture('occ'),
        emissiveTexture: fakeTexture('emi'),
      },
      tangents: QUAD_TANGENTS,
    });
    expect(prim.isPbr).toBe(true);
    expect(prim.doubleSided).toBe(true);
    expect(prim.hasTangents).toBe(true);
    expect(prim.color.red).toBeCloseTo(0.2, 12);
    expect(prim.color.alpha).toBeCloseTo(0.8, 12);
    expect(h.buffers.find((b) => b.label === 'Primitive.TangentVBO')!.size).toBe(QUAD_TANGENTS.byteLength);
    const flags = PBR_FLAG_MR_TEXTURE | PBR_FLAG_NORMAL_TEXTURE | PBR_FLAG_OCCLUSION_TEXTURE | PBR_FLAG_EMISSIVE_TEXTURE | PBR_FLAG_ALPHA_MASK;
    expect(flags).toBe(31);
    expect(lastPbrWrite(h)).toEqual(Array.from(new Float32Array([
      0.2, 0.4, 0.6, 0.8,
      0.3, 0.7, 0.8, 0.5,
      1, 0.5, 0, 0,
      0.25, flags, 0, 0,
    ])));

    // color / alpha 改写 → 重传 PBR 材质 UBO 的 baseColorFactor
    const before = h.writes.filter((w) => w.label === 'Primitive.PbrMaterialUBO').length;
    prim.color = new Color(0, 1, 0, 1);
    prim.alpha = 0.5;
    const after = h.writes.filter((w) => w.label === 'Primitive.PbrMaterialUBO');
    expect(after.length).toBe(before + 2);
    expect(Array.from(after[after.length - 1].f32).slice(0, 4)).toEqual([0, 1, 0, 0.5]);
  });

  it('drawPbr：绑组 0/1/2（组 2 = UBO + 4 贴图视图）、顶点槽 0 + 切线槽 1、drawIndexed；绑定组按 BGL 身份缓存', () => {
    const { h, ctx } = makeHarness();
    const opaque = buildOpaquePipeline(ctx, 'depth32float');
    const pbr = buildPbrPipelines(ctx, 'depth32float', opaque);
    const prim = new Primitive(ctx, {
      vertices: QUAD_VERTS, indices: QUAD_IDX,
      pbr: { metallicFactor: 1, roughnessFactor: 0.4, metallicRoughnessTexture: fakeTexture('mr') },
      tangents: QUAD_TANGENTS,
    });
    const bindCalls: Array<{ fn: string; args: unknown[] }> = [];
    const pass = {
      setBindGroup: (...args: unknown[]) => bindCalls.push({ fn: 'setBindGroup', args }),
      setVertexBuffer: (...args: unknown[]) => bindCalls.push({ fn: 'setVertexBuffer', args }),
      setIndexBuffer: (...args: unknown[]) => bindCalls.push({ fn: 'setIndexBuffer', args }),
      drawIndexed: (...args: unknown[]) => bindCalls.push({ fn: 'drawIndexed', args }),
    } as unknown as GPURenderPassEncoder;
    const pipeline = pbr.singleSided.tangents;
    const cameraBG = { label: 'cameraBG' } as unknown as GPUBindGroup;
    prim.drawPbr(pass, cameraBG, pipeline);

    expect(bindCalls.filter((c) => c.fn === 'setBindGroup').map((c) => c.args[0])).toEqual([0, 1, 2]);
    // 组 2：5 项，binding 0 = PBR UBO，1-4 = 贴图视图（缺省 = 1×1 白占位视图）
    const bg2 = h.bindGroups.find((b) => b.label === 'Primitive.PbrMaterialBG')!;
    expect(bg2.layout).toBe(pbr.materialBindGroupLayout);
    expect(bg2.entries.map((e) => e.binding)).toEqual([0, 1, 2, 3, 4]);
    expect(bg2.entries[1].resource).toEqual({ label: 'mr.view' });
    expect(bg2.entries[2].resource).toEqual({ label: 'Primitive.PbrPlaceholder.View' });
    // 顶点槽：0 + 切线槽 1；索引 uint32；画 6 个索引
    expect(bindCalls.filter((c) => c.fn === 'setVertexBuffer').map((c) => c.args[0])).toEqual([0, 1]);
    expect(bindCalls.find((c) => c.fn === 'setIndexBuffer')!.args[1]).toBe('uint32');
    expect(bindCalls.find((c) => c.fn === 'drawIndexed')!.args[0]).toBe(6);
    // 组 1（模型 UBO + baseColor + 采样器）由 drawPbr 兜底建过
    expect(h.bindGroups.some((b) => b.label === 'Primitive.OpaqueBG')).toBe(true);

    // 二次绘制复用同一组 2 绑定（不重复 createBindGroup）
    const bgCount = h.bindGroups.length;
    prim.drawPbr(pass, cameraBG, pipeline);
    expect(h.bindGroups.length).toBe(bgCount);
  });

  it('无切线变体只绑顶点槽 0；非 PBR 图元不建 PBR 资源、tangents 被忽略', () => {
    const { h, ctx } = makeHarness();
    const opaque = buildOpaquePipeline(ctx, 'depth32float');
    const pbr = buildPbrPipelines(ctx, 'depth32float', opaque);
    const pbrPrim = new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, pbr: {} });
    const slots: unknown[] = [];
    const pass = {
      setBindGroup: () => {}, setVertexBuffer: (s: unknown) => slots.push(s),
      setIndexBuffer: () => {}, drawIndexed: () => {},
    } as unknown as GPURenderPassEncoder;
    pbrPrim.drawPbr(pass, {} as GPUBindGroup, pbr.singleSided.noTangents);
    expect(slots).toEqual([0]);

    const legacy = new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, tangents: QUAD_TANGENTS });
    expect(legacy.isPbr).toBe(false);
    expect(legacy.hasTangents).toBe(false);
    expect(legacy.doubleSided).toBe(false);
  });

  it('destroy 释放 PBR UBO / 占位纹理 / 切线缓冲', () => {
    const { h, ctx } = makeHarness();
    const prim = new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, pbr: {}, tangents: QUAD_TANGENTS });
    const ubo = h.buffers.find((b) => b.label === 'Primitive.PbrMaterialUBO')!;
    const tan = h.buffers.find((b) => b.label === 'Primitive.TangentVBO')!;
    prim.destroy();
    expect(ubo.destroyed).toBe(true);
    expect(tan.destroyed).toBe(true);
    expect(h.buffers.some((b) => b.label === 'Primitive.PbrMaterialUBO' && !b.destroyed)).toBe(false);
  });

  it('PrimitiveCollection.hasPbr：只看可见、不透明的 PBR 图元', () => {
    const { ctx } = makeHarness();
    const col = new PrimitiveCollection();
    expect(col.hasPbr).toBe(false);
    const legacy = col.add(new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX }));
    expect(col.hasPbr).toBe(false);
    const pbr = col.add(new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, pbr: {} }));
    expect(col.hasPbr).toBe(true);
    pbr.show = false;
    expect(col.hasPbr).toBe(false);
    pbr.show = true;
    const pbrTransparent = col.add(new Primitive(ctx, { vertices: QUAD_VERTS, indices: QUAD_IDX, pbr: {}, translucent: true }));
    expect(col.hasPbr).toBe(true);
    pbr.show = false;
    expect(col.hasPbr).toBe(false);
    expect(pbrTransparent.isPbr).toBe(true);
    col.remove(legacy);
    col.remove(pbr);
    col.remove(pbrTransparent);
    expect(col.hasPbr).toBe(false);
  });
});

// ── 4. GBufferPass：5 附件 / 清空 0 / isPbr 选管线 ────────────────────────────

interface FakeDrawPrim {
  label: string;
  show: boolean;
  translucent: boolean;
  unlit: boolean;
  isPbr: boolean;
  doubleSided: boolean;
  hasTangents: boolean;
}

function makeFakePrim(init: Partial<FakeDrawPrim> & { label: string }): FakeDrawPrim & {
  drawn: string[];
} {
  const p = {
    show: true, translucent: false, unlit: false, isPbr: false, doubleSided: false, hasTangents: false,
    drawn: [] as string[],
    boundingSphere: { center: { x: 0, y: 0, z: 0 }, radius: 0 },
    drawOpaque(_pass: GPURenderPassEncoder, _cg: GPUBindGroup) { p.drawn.push('opaque'); },
    drawPbr(_pass: GPURenderPassEncoder, _cg: GPUBindGroup, pipeline: { label?: string }) {
      p.drawn.push(`pbr@${pipeline.label}`);
    },
    ...init,
  };
  return p;
}

/** GBufferPass execute 的假 encoder：记录 render pass 描述与 setPipeline 序列。 */
function makeRecordingEncoder() {
  const pipelineCalls: string[] = [];
  const descs: GPURenderPassDescriptor[] = [];
  const encoder = {
    beginRenderPass: (desc: GPURenderPassDescriptor) => {
      descs.push(desc);
      return {
        setPipeline: (p: { label?: string }) => { pipelineCalls.push(p.label ?? ''); },
        setBindGroup: () => {}, setVertexBuffer: () => {}, setIndexBuffer: () => {},
        drawIndexed: () => {}, draw: () => {}, end: () => {},
      };
    },
  } as unknown as GPUCommandEncoder;
  return { encoder, pipelineCalls, descs };
}

function makeGBufferInputs(
  ctx: Context,
  h: ReturnType<typeof makeHarness>,
  prims: FakeDrawPrim[],
  hasPbr: boolean,
) {
  const opaque = buildOpaquePipeline(ctx, 'depth32float');
  const unlit = buildUnlitPipeline(ctx, 'depth32float', opaque);
  const globe = buildGlobePipeline(ctx, 'depth32float', opaque);
  h.pipelines.length = 0; // 只关心 GBufferPass 之后的构建
  h.modules.length = 0;
  return {
    globe: { show: false, enableLighting: true, primitive: null, drawTiles: () => {} } as never,
    primitives: { opaque: prims, get hasPbr() { return hasPbr; } } as never,
    cameraBindGroup: {} as GPUBindGroup,
    opaquePipeline: opaque,
    unlitPipeline: unlit,
    globePipeline: globe,
    frustumCullingEnabled: () => false,
  };
}

describe('GBufferPass：5 颜色附件 + PBR 管线惰性构建 + isPbr 选管线', () => {
  it('_create 建 5 色 + 深度；material / emissive = rgba8unorm + COPY_SRC；render pass 清空全 0', () => {
    const { h, ctx } = makeHarness();
    const inputs = makeGBufferInputs(ctx, h, [], false);
    const gpass = new GBufferPass(ctx, 16, 8, inputs);
    gpass.prepare();
    const gbTex = h.textures.filter((t) => t.label?.startsWith('GBuffer.'));
    expect(gbTex.map((t) => [t.label, t.format])).toEqual([
      ['GBuffer.Albedo', 'rgba8unorm'],
      ['GBuffer.Normal', 'rgba16float'],
      ['GBuffer.WorldPos', 'rgba32float'],
      ['GBuffer.Material', 'rgba8unorm'],
      ['GBuffer.Emissive', 'rgba8unorm'],
      ['GBuffer.Depth', 'depth32float'],
    ]);
    const COPY_SRC = GPUTextureUsage.COPY_SRC;
    expect(h.textures.find((t) => t.label === 'GBuffer.Material')!.usage & COPY_SRC).toBe(COPY_SRC);
    expect(h.textures.find((t) => t.label === 'GBuffer.Emissive')!.usage & COPY_SRC).toBe(COPY_SRC);
    const t = gpass.textures;
    expect(t.material).toBeDefined();
    expect(t.emissive).toBeDefined();
    expect(t.materialView).toBeDefined();
    expect(t.emissiveView).toBeDefined();
    expect(gpass.getMaterialTexture()).toBe(t.material);
    expect(gpass.getEmissiveTexture()).toBe(t.emissive);

    const { encoder, descs } = makeRecordingEncoder();
    gpass.execute(encoder);
    const atts = descs[0].colorAttachments as GPURenderPassColorAttachment[];
    expect(atts).toHaveLength(GBUFFER_ATTACHMENT_COUNT);
    expect(atts.map((a) => (a.view as unknown as { label: string }).label)).toEqual([
      'GBuffer.Albedo.View', 'GBuffer.Normal.View', 'GBuffer.WorldPos.View',
      'GBuffer.Material.View', 'GBuffer.Emissive.View',
    ]);
    for (const a of atts) {
      expect(a.clearValue).toEqual({ r: 0, g: 0, b: 0, a: 0 });
      expect(a.loadOp).toBe('clear');
      expect(a.storeOp).toBe('store');
    }
  });

  it('PBR 管线按 hasPbr 惰性建、只建一次；无 PBR 图元不编译 PBR 着色器模块', () => {
    const { h, ctx } = makeHarness();
    const inputs = makeGBufferInputs(ctx, h, [], false);
    const gpass = new GBufferPass(ctx, 8, 8, inputs);
    const internal = gpass as unknown as { _pbrPipelines: PbrPipelines | null };
    gpass.prepare();
    expect(internal._pbrPipelines).toBeNull();
    expect(h.modules.map((m) => m.label)).toEqual([]);
    expect(h.pipelines).toHaveLength(0);
    gpass.prepare();
    expect(h.pipelines).toHaveLength(0);

    // 换成有 PBR 图元的集合 → 建四条 PBR 管线（组 2 布局 1 个 + 管线 4 条）且只建一次
    const pbrInputs = makeGBufferInputs(ctx, h, [makeFakePrim({ label: 'p', isPbr: true })], true);
    const gpass2 = new GBufferPass(ctx, 8, 8, pbrInputs);
    gpass2.prepare();
    const internal2 = gpass2 as unknown as { _pbrPipelines: PbrPipelines | null };
    expect(internal2._pbrPipelines).not.toBeNull();
    expect(h.modules.map((m) => m.label)).toEqual(['GBufferPbrShader']);
    expect(h.pipelines.map((p) => p.label)).toEqual([
      'PbrPipeline', 'PbrPipelineNoTangents', 'PbrDoubleSidedPipeline', 'PbrDoubleSidedPipelineNoTangents',
    ]);
    gpass2.prepare();
    expect(h.pipelines).toHaveLength(4);
  });

  it('execute：legacy opaque / PBR 四变体 / unlit 按图元依次切管线，PBR 图元走 drawPbr', () => {
    const { h, ctx } = makeHarness();
    const legacyA = makeFakePrim({ label: 'legacyA' });
    const pbrNoTan = makeFakePrim({ label: 'pbrNoTan', isPbr: true });
    const pbrTan = makeFakePrim({ label: 'pbrTan', isPbr: true, hasTangents: true });
    const pbrDouble = makeFakePrim({ label: 'pbrDouble', isPbr: true, doubleSided: true });
    const legacyUnlit = makeFakePrim({ label: 'legacyUnlit', unlit: true });
    const pbrDoubleTan = makeFakePrim({ label: 'pbrDoubleTan', isPbr: true, doubleSided: true, hasTangents: true });
    const prims = [legacyA, pbrNoTan, pbrTan, pbrDouble, legacyUnlit, pbrDoubleTan];
    const inputs = makeGBufferInputs(ctx, h, prims, true);
    const gpass = new GBufferPass(ctx, 8, 8, inputs);
    gpass.prepare();
    const { encoder, pipelineCalls } = makeRecordingEncoder();
    gpass.execute(encoder);

    expect(pipelineCalls).toEqual([
      'OpaquePipeline',                  // execute 起始
      'PbrPipelineNoTangents',           // pbrNoTan
      'PbrPipeline',                     // pbrTan
      'PbrDoubleSidedPipelineNoTangents', // pbrDouble（双面、无切线）
      'UnlitPipeline',                   // legacyUnlit
      'PbrDoubleSidedPipeline',          // pbrDoubleTan（双面 + 切线）
    ]);
    expect(legacyA.drawn).toEqual(['opaque']);
    expect(legacyUnlit.drawn).toEqual(['opaque']);
    expect(pbrNoTan.drawn).toEqual(['pbr@PbrPipelineNoTangents']);
    expect(pbrTan.drawn).toEqual(['pbr@PbrPipeline']);
    expect(pbrDouble.drawn).toEqual(['pbr@PbrDoubleSidedPipelineNoTangents']);
    expect(pbrDoubleTan.drawn).toEqual(['pbr@PbrDoubleSidedPipeline']);
  });
});


