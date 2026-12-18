import { beforeAll, describe, expect, it, vi } from 'vitest';
import {
  LIGHTING_SHADER,
  LIGHTING_SHADER_HDR,
  LIGHTING_SHADER_SHADOW,
  LIGHTING_SHADER_SHADOW_HDR,
  LIGHTING_SHADER_CLOUD,
  LIGHTING_SHADER_CLOUD_HDR,
  LIGHTING_SHADER_SHADOW_CLOUD,
  LIGHTING_SHADER_SHADOW_CLOUD_HDR,
  LIGHTING_SHADER_AP,
  LIGHTING_SHADER_AP_HDR,
  LIGHTING_SHADER_AP_SHADOW,
  LIGHTING_SHADER_AP_SHADOW_HDR,
  LIGHTING_SHADER_AP_CLOUD,
  LIGHTING_SHADER_AP_CLOUD_HDR,
  LIGHTING_SHADER_AP_SHADOW_CLOUD,
  LIGHTING_SHADER_AP_SHADOW_CLOUD_HDR,
  injectShadowCore,
  injectCloudShadowCore,
  injectAPCore,
  injectLocalLightCore,
  injectSsaoCore,
  selectLightingShader,
  LIGHTING_GROUP3_BINDINGS,
  type LightingAdvancedOptions,
} from '../src/shaders/LightingShader';
import {
  SSAO_AO_WGSL,
  SSAO_DENOISE_WGSL,
  SSAO_AO_FORMAT,
  SSAO_RAW_FORMAT,
  SSAO_DEFAULTS,
  SSAO_KERNEL_SAMPLES,
  SSAO_KERNEL_UBO_BYTES,
  SSAO_PARAMS_UBO_BYTES,
  SSAO_DENOISE_PARAMS_UBO_BYTES,
  ssaoProjectToUv,
  ssaoTangentFrame,
  ssaoViewTransform,
} from '../src/shaders/SsaoShader';
import {
  PointLight,
  SpotLight,
  RectAreaLight,
  HemisphereLight,
  LocalLightManager,
  LocalLightKind,
  LOCAL_LIGHT_UBO_BYTES,
  LOCAL_LIGHT_UBO_FLOATS,
  LOCAL_LIGHT_HEADER_FLOATS,
  FLOATS_PER_LOCAL_LIGHT,
  MAX_LOCAL_LIGHTS,
  computeDistanceAttenuation,
  evaluateLocalLighting,
  rectAreaLightBasis,
} from '../src/scene/LocalLight';
import {
  generateSsaoKernel,
  generateSsaoNoise,
} from '../src/postprocessing/ScreenSpaceEffects';
import { LightingPass } from '../src/scene/passes/LightingPass';
import type {
  CloudShadowReceiverBinding,
  AerialReceiverBinding,
} from '../src/scene/passes/LightingPass';
import type { ShadowReceiverBinding } from '../src/shadow/ShadowMap';
import { SsaoPass } from '../src/scene/passes/SsaoPass';
import type { GBufferPass } from '../src/scene/passes/GBufferPass';
import { Scene } from '../src/scene/Scene';
import { Camera } from '../src/scene/Camera';
import { Cartesian3 } from '../src/math/Cartesian3';
import { Matrix4 } from '../src/math/Matrix4';
import type { Context } from '../src/renderer/Context';
import { CAMERA_UBO_SIZE } from '../src/renderer/CameraUniforms';

/**
 * 局部光源 + SSAO 接入 LightingPass（任务书 B）—— 纯 CPU / 字符串 / 记录型桩 device
 * 验证（无真实 WebGPU；桩范式沿用 tests/effect/cloudLayer.spec.ts）：
 *   1. selectLightingShader 4 参数 16 组合逐字节零回归；第 5 参数的高级变体
 *      （局部光 / SSAO / 二者）按 binding 8 / 9-10 落地、两两不同、惰性缓存；
 *   2. injectLocalLightCore / injectSsaoCore 锚点注入：花括号配平、与 CSSM / 云影 / AP
 *      任意顺序链式组合、对未激活变体零影响、锚点漂移抛错；48 个新变体 + SsaoShader
 *      两个模块过 WGSL 静态守卫（未解析调用 / 未解析常量 / 重复定义 / let 重赋值 /
 *      保留字声明）；
 *   3. mock device 下 LightingPass：默认关闭与改动前一致（2 组 + 原变体 + 只绑 0/1）；
 *      激活局部光 / SSAO → pipeline layout 恰好 4 组、BGL3 按激活并集含 binding 8
 *      （SSAO 再含 9/10）、阴影未开时插入空占位组 2；
 *   4. SSAO 纯函数（核 / 噪声 / 视图变换 / 屏幕投影 / 切线基）数值正确；SsaoPass
 *      资源尺寸、UBO 写入（米 → 归一化）、resize / GBuffer 重建时的身份变化；
 *   5. LocalLightManager.packUniformBuffer 字节布局不变 + 矩形面光源 right 的角编码
 *      可在 GPU 侧精确还原；CPU 参考与「按 UBO 数据求值的 WGSL 镜像」同向。
 */

const ES = Camera.EARTH_SCALE;

/** GPU 常量（mock 环境注入，与 WebGPU 枚举无对应要求）。 */
const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;
const STAGE_COMPUTE = 4;

interface WriteRec {
  label: string;
  f32: Float32Array;
}

interface BglRec {
  label: string | undefined;
  entries: GPUBindGroupLayoutEntry[];
}

interface PipelineLayoutRec {
  label: string | undefined;
  bindGroupLayouts: BglRec[];
}

interface BindGroupRec {
  label: string | undefined;
  layout: BglRec;
  entries: GPUBindGroupEntry[];
}

interface TextureRec {
  desc: GPUTextureDescriptor;
  views: { label: string | undefined; id: number }[];
  destroy: ReturnType<typeof vi.fn>;
}

interface MockHarness {
  ctx: Context;
  writes: WriteRec[];
  buffers: { label: string; size: number; destroyed: boolean; destroy: ReturnType<typeof vi.fn> }[];
  textures: TextureRec[];
  samplers: GPUSamplerDescriptor[];
  modules: { code: string; label?: string }[];
  renderPipelines: GPURenderPipelineDescriptor[];
  pipelineLayouts: PipelineLayoutRec[];
  bgls: BglRec[];
  bindGroups: BindGroupRec[];
  writeTextures: { bytesPerRow: number; rowsPerImage: number; data: Float32Array }[];
}

/** 记录型桩 Context：捕获 createBuffer / writeBuffer / 管线与模块 / BGL / bind group 创建。 */
function makeHarness(width = 64, height = 64): MockHarness {
  const h: MockHarness = {
    writes: [],
    buffers: [],
    textures: [],
    samplers: [],
    modules: [],
    renderPipelines: [],
    pipelineLayouts: [],
    bgls: [],
    bindGroups: [],
    writeTextures: [],
    ctx: null as unknown as Context,
  };
  let viewSeq = 0;

  const recordWrite = (buffer: { label?: string }, data: BufferSource): void => {
    h.writes.push({ label: buffer?.label ?? '', f32: new Float32Array(data as Float32Array) });
  };

  const device = {
    createBuffer: (desc: GPUBufferDescriptor) => {
      const b = { label: desc.label ?? '', size: desc.size, destroyed: false, destroy: vi.fn(() => { b.destroyed = true; }) };
      h.buffers.push(b);
      return b;
    },
    createTexture: (desc: GPUTextureDescriptor) => {
      const rec: TextureRec = { desc, views: [], destroy: vi.fn() };
      h.textures.push(rec);
      return {
        label: desc.label,
        createView: (v?: GPUTextureViewDescriptor) => {
          const view = { label: v?.label ?? `${desc.label}.View`, id: viewSeq++ };
          rec.views.push(view);
          return view;
        },
        destroy: rec.destroy,
      };
    },
    createSampler: (desc: GPUSamplerDescriptor) => {
      h.samplers.push(desc);
      return { label: desc.label };
    },
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor): BglRec => {
      const rec: BglRec = { label: d.label, entries: d.entries };
      h.bgls.push(rec);
      return rec;
    },
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor): PipelineLayoutRec => {
      const rec: PipelineLayoutRec = { label: d.label, bindGroupLayouts: d.bindGroupLayouts as BglRec[] };
      h.pipelineLayouts.push(rec);
      return { label: d.label, getBindGroupLayout: (i: number) => rec.bindGroupLayouts[i] } as unknown as GPUPipelineLayout;
    },
    createShaderModule: (d: GPUShaderModuleDescriptor) => {
      h.modules.push({ code: d.code as string, label: d.label });
      return { label: d.label };
    },
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      h.renderPipelines.push(d);
      return { label: d.label };
    },
    createBindGroup: (d: GPUBindGroupDescriptor): BindGroupRec => {
      const rec: BindGroupRec = { label: d.label, layout: d.layout as BglRec, entries: d.entries };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer: vi.fn((buffer: { label?: string }, _offset: number, data: BufferSource) => recordWrite(buffer, data)),
      writeTexture: vi.fn(
        (_dst: GPUImageCopyTexture, data: BufferSource, layout: GPUTexelCopyBufferLayout, _size: GPUExtent3D) => {
          h.writeTextures.push({
            bytesPerRow: layout.bytesPerRow ?? 0,
            rowsPerImage: layout.rowsPerImage ?? 0,
            data: new Float32Array(data as Float32Array),
          });
        },
      ),
    },
  };

  const writeBuffer = vi.fn((buffer: { label?: string }, _offset: number, data: BufferSource) => recordWrite(buffer, data));

  h.ctx = {
    initialized: true,
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: width,
    drawingBufferHeight: height,
    writeBuffer,
  } as unknown as Context;

  return h;
}

function makeEncoder(): {
  encoder: GPUCommandEncoder;
  renderPasses: Record<string, ReturnType<typeof vi.fn>>[];
} {
  const renderPasses: Record<string, ReturnType<typeof vi.fn>>[] = [];
  const encoder = {
    beginRenderPass: vi.fn((desc: GPURenderPassDescriptor) => {
      const p = {
        desc,
        setPipeline: vi.fn(),
        setBindGroup: vi.fn(),
        draw: vi.fn(),
        end: vi.fn(),
      };
      renderPasses.push(p);
      return p;
    }),
  } as unknown as GPUCommandEncoder;
  return { encoder, renderPasses };
}

let gbufferSeq = 0;
function makeGBufferFake(): GBufferPass {
  gbufferSeq += 1;
  const id = gbufferSeq;
  return {
    textures: {
      albedoView: { label: `gb${id}.albedo` },
      normalView: { label: `gb${id}.normal` },
      worldPosView: { label: `gb${id}.worldPos` },
      materialView: { label: `gb${id}.material` },
      emissiveView: { label: `gb${id}.emissive` },
      depthView: { label: `gb${id}.depth` },
    },
    sampler: { label: `gb${id}.sampler` },
  } as unknown as GBufferPass;
}

function lastWrite(h: MockHarness, label: string): WriteRec | undefined {
  const list = h.writes.filter((w) => w.label === label);
  return list[list.length - 1];
}

function lastLayout(h: MockHarness): PipelineLayoutRec {
  return h.pipelineLayouts[h.pipelineLayouts.length - 1];
}

function bglBindings(bgl: BglRec): number[] {
  return bgl.entries.map((e) => e.binding);
}

function fragmentTargetFormat(pipeline: GPURenderPipelineDescriptor): GPUTextureFormat | undefined | null {
  return (pipeline.fragment as GPUFragmentState).targets?.[0]?.format;
}

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { TEXTURE_BINDING: 0x100, STORAGE_BINDING: 0x80, COPY_DST: 0x08, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: STAGE_VERTEX, FRAGMENT: STAGE_FRAGMENT, COMPUTE: STAGE_COMPUTE };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40, COPY_DST: 0x08 };
});

// ── WGSL 静态守卫（tests/shaders/wgslLetReassign.spec.ts 同款规则的精简副本）────

function stripWgslComments(wgsl: string): string {
  return wgsl
    .split('\n')
    .map((l) => l.replace(/\/\/.*$/, ''))
    .join('\n')
    .replace(/\/\*[\s\S]*?\*\//g, '');
}

const WGSL_BUILTINS = new Set([
  // 类型构造
  'vec2', 'vec3', 'vec4', 'vec2f', 'vec3f', 'vec2u', 'vec3u', 'vec2i', 'vec3i', 'vec4f',
  'mat2x2', 'mat3x3', 'mat4x4', 'mat3x3f', 'f32', 'u32', 'i32', 'bool', 'array',
  // 数学
  'dot', 'cross', 'distance', 'length', 'normalize', 'reflect', 'refract', 'faceForward',
  'abs', 'sign', 'clamp', 'saturate', 'min', 'max', 'mix', 'step', 'smoothstep', 'fma',
  'floor', 'ceil', 'round', 'trunc', 'fract', 'modf', 'lerp', 'pow', 'exp', 'exp2', 'log', 'log2',
  'sqrt', 'inverseSqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2', 'sinh', 'cosh', 'tanh',
  'select', 'unpack4x8snorm',
  // 纹理/采样
  'textureSample', 'textureSampleLevel', 'textureSampleCompare', 'textureSampleCompareLevel',
  'textureLoad', 'textureStore', 'textureDimensions', 'textureNumLevels', 'textureGather',
  // 原子/位/派生
  'atomicLoad', 'atomicStore', 'atomicAdd', 'atomicMax', 'atomicMin', 'atomicExchange',
  'dpdx', 'dpdy', 'fwidth', 'dpdxCoarse', 'dpdyCoarse',
  // 构造/转换辅助
  'bitcast', 'countOneBits', 'reverseBits', 'all', 'any', 'transpose', 'determinant',
]);

const KEYWORDS_NOT_CALLS = new Set([
  'if', 'for', 'while', 'switch', 'return', 'discard', 'let', 'var', 'const', 'fn', 'struct', 'loop', 'break', 'continue', 'else',
]);

/** 调用了但未定义且非 builtin 的标识符。 */
function scanUnresolvedCalls(wgsl: string): string[] {
  const cleaned = stripWgslComments(wgsl);
  const defined = new Set<string>();
  for (const m of cleaned.matchAll(/\bfn\s+([a-zA-Z_]\w*)\s*[<(]/g)) defined.add(m[1]);
  const called = new Set<string>();
  for (const m of cleaned.matchAll(/(?<![.\w@$])([a-zA-Z_]\w*)\s*\(/g)) {
    if (!KEYWORDS_NOT_CALLS.has(m[1])) called.add(m[1]);
  }
  return [...called].filter((n) => !defined.has(n) && !WGSL_BUILTINS.has(n))
    .map((n) => `调用 "${n}(" 无 fn 定义且非 builtin`);
}

/** 引用的全大写标识符（≥ 2 字符）必须有同名声明。 */
function scanUnresolvedConsts(wgsl: string): string[] {
  const cleaned = stripWgslComments(wgsl);
  const defined = new Set<string>();
  for (const m of cleaned.matchAll(/\bconst\s+([A-Za-z_]\w*)/g)) defined.add(m[1]);
  for (const m of cleaned.matchAll(/\b(?:let|var|fn|struct)\s+([A-Za-z_]\w*)/g)) defined.add(m[1]);
  const unresolved = new Set<string>();
  for (const m of cleaned.matchAll(/\b([A-Z][A-Z0-9_]{1,})\b/g)) {
    if (!defined.has(m[1])) unresolved.add(m[1]);
  }
  return [...unresolved].map((n) => `引用大写常量 "${n}" 无声明`);
}

/** fn / 模块级 const 在同一模块定义两次。 */
function scanDuplicateDefs(wgsl: string): string[] {
  const cleaned = stripWgslComments(wgsl);
  const counts = new Map<string, number>();
  for (const m of cleaned.matchAll(/\bfn\s+([A-Za-z_]\w*)\s*[(<]/g)) counts.set(m[1], (counts.get(m[1]) ?? 0) + 1);
  for (const m of cleaned.matchAll(/(?:^|\n)\s*const\s+([A-Za-z_]\w*)\s*:/g)) counts.set(m[1], (counts.get(m[1]) ?? 0) + 1);
  return [...counts.entries()].filter(([, n]) => n > 1).map(([name, n]) => `"${name}" 定义 ${n} 次`);
}

/** `let X` 声明后 30 行内被重赋值（应改 var）。 */
function scanLetReassign(wgsl: string): string[] {
  const hits: string[] = [];
  const blocks = stripWgslComments(wgsl).split(/(?=^(?:@\w+\s*\n)?fn\s)/m);
  for (const block of blocks) {
    const lines = block.split('\n');
    lines.forEach((line, i) => {
      const decl = line.match(/^\s*let\s+([a-zA-Z_]\w*)\s*(?::[^=]+)?=/);
      if (!decl) return;
      const re = new RegExp(`^\\s*${decl[1]}\\s*(?:\\+=|-=|\\*=|/=|%=)(?!=)|^\\s*${decl[1]}\\s*=(?!=)`);
      for (let j = i + 1; j < Math.min(i + 30, lines.length); j++) {
        if (re.test(lines[j])) { hits.push(`let "${decl[1]}" 在行 ${j + 1} 被重赋值`); break; }
      }
    });
  }
  return hits;
}

const WGSL_RESERVED = new Set([
  'NULL', 'Self', 'abstract', 'active', 'alignas', 'alignof', 'as', 'asm', 'asm_fragment', 'async', 'attribute', 'auto',
  'await', 'become', 'binding_array', 'cast', 'catch', 'class', 'co_await', 'co_return', 'co_yield', 'coherent',
  'column_major', 'common', 'compile', 'compile_fragment', 'concept', 'const_cast', 'consteval', 'constexpr', 'constinit',
  'crate', 'debugger', 'decltype', 'delete', 'demote', 'demote_to_helper', 'do', 'dynamic_cast', 'enum', 'explicit',
  'export', 'extends', 'extern', 'external', 'fallthrough', 'filter', 'final', 'finally', 'friend', 'from', 'fxGroup',
  'get', 'goto', 'groupshared', 'highp', 'impl', 'implements', 'import', 'inline', 'instanceof', 'interface', 'layout',
  'lowp', 'macro', 'macro_rules', 'match', 'mediump', 'meta', 'mod', 'module', 'move', 'mut', 'mutable', 'namespace',
  'new', 'nil', 'noexcept', 'noinline', 'nointerpolation', 'non_coherent', 'noncoherent', 'noperspective', 'null',
  'nullptr', 'of', 'operator', 'package', 'packoffset', 'partition', 'pass', 'patch', 'pixelfragment', 'precise',
  'precision', 'premerge', 'priv', 'protected', 'pub', 'public', 'readonly', 'ref', 'regardless', 'register',
  'reinterpret_cast', 'require', 'resource', 'restrict', 'self', 'set', 'shared', 'sizeof', 'smooth', 'snorm',
  'static', 'static_assert', 'static_cast', 'std', 'subroutine', 'super', 'target', 'template', 'this', 'thread_local',
  'throw', 'trait', 'try', 'type', 'typedef', 'typeid', 'typename', 'typeof', 'union', 'unless', 'unorm', 'unsafe',
  'unsized', 'use', 'using', 'varying', 'virtual', 'volatile', 'wgsl', 'where', 'while', 'writeonly', 'yield',
]);

function scanReservedDecls(wgsl: string): string[] {
  const hits: string[] = [];
  for (const m of stripWgslComments(wgsl).matchAll(/\b(?:let|var|const|fn|struct)\s+([a-zA-Z_]\w*)/g)) {
    if (WGSL_RESERVED.has(m[1])) hits.push(`声明 "${m[1]}" 是 WGSL 保留关键字`);
  }
  return hits;
}

/** 花括号配平（去注释后 `{` 与 `}` 数量相等，且前缀深度永不为负）。 */
function braceBalanced(wgsl: string): boolean {
  let depth = 0;
  for (const ch of stripWgslComments(wgsl)) {
    if (ch === '{') depth++;
    else if (ch === '}') { depth--; if (depth < 0) return false; }
  }
  return depth === 0;
}

function wgslGuard(wgsl: string, label: string): string[] {
  return [
    ...scanUnresolvedCalls(wgsl), ...scanUnresolvedConsts(wgsl), ...scanDuplicateDefs(wgsl),
    ...scanLetReassign(wgsl), ...scanReservedDecls(wgsl),
  ].map((s) => `${label}: ${s}`);
}

// ── 变体工具：尾段 / 核心 ─────────────────────────────────────────────────────

/** LDR 尾段（LightingShader.TAIL_LDR 的逐字节副本；用于从导出常量切出核心）。 */
const TAIL_LDR = `
  // Tone mapping (Reinhard) — 地表像素跳过（显示色数据直通，见 fs_main isGlobe 注释）
  if (!isGlobe) {
    color = color / (color + vec3<f32>(1.0));
  }

  // Gamma correction — 地表像素跳过
  if (!isGlobe) {
    color = pow(color, vec3<f32>(1.0 / 2.2));
  }

  return vec4<f32>(color, 1.0);
}
`;

/** HDR 尾段（LightingShader.TAIL_HDR 的逐字节副本）。 */
const TAIL_HDR = `
  // P2 HDR passthrough: tone mapping + gamma move to ToneMappingPass
  return vec4<f32>(color, 1.0);
}
`;

function tailOf(hdr: boolean): string {
  return hdr ? TAIL_HDR : TAIL_LDR;
}

/** 剥掉尾段取核心；不是光照变体（尾段不匹配）即抛错。 */
function coreOf(variant: string, hdr: boolean): string {
  const tail = tailOf(hdr);
  if (!variant.endsWith(tail)) throw new Error('coreOf: variant does not end with its tail');
  return variant.slice(0, variant.length - tail.length);
}

/** 期望映射（atmosphereAerial.spec 同款）：4 开关 → 既有导出常量。 */
const EXPECT_BASE = (hdr: boolean, shadow: boolean, cloud: boolean, aerial: boolean): string => {
  if (!aerial) {
    if (!shadow) return cloud ? (hdr ? LIGHTING_SHADER_CLOUD_HDR : LIGHTING_SHADER_CLOUD)
                              : (hdr ? LIGHTING_SHADER_HDR : LIGHTING_SHADER);
    return cloud ? (hdr ? LIGHTING_SHADER_SHADOW_CLOUD_HDR : LIGHTING_SHADER_SHADOW_CLOUD)
                 : (hdr ? LIGHTING_SHADER_SHADOW_HDR : LIGHTING_SHADER_SHADOW);
  }
  if (!shadow) return cloud ? (hdr ? LIGHTING_SHADER_AP_CLOUD_HDR : LIGHTING_SHADER_AP_CLOUD)
                            : (hdr ? LIGHTING_SHADER_AP_HDR : LIGHTING_SHADER_AP);
  return cloud ? (hdr ? LIGHTING_SHADER_AP_SHADOW_CLOUD_HDR : LIGHTING_SHADER_AP_SHADOW_CLOUD)
               : (hdr ? LIGHTING_SHADER_AP_SHADOW_HDR : LIGHTING_SHADER_AP_SHADOW);
};

const BASE_VARIANTS = [
  LIGHTING_SHADER, LIGHTING_SHADER_HDR, LIGHTING_SHADER_SHADOW, LIGHTING_SHADER_SHADOW_HDR,
  LIGHTING_SHADER_CLOUD, LIGHTING_SHADER_CLOUD_HDR, LIGHTING_SHADER_SHADOW_CLOUD, LIGHTING_SHADER_SHADOW_CLOUD_HDR,
  LIGHTING_SHADER_AP, LIGHTING_SHADER_AP_HDR, LIGHTING_SHADER_AP_SHADOW, LIGHTING_SHADER_AP_SHADOW_HDR,
  LIGHTING_SHADER_AP_CLOUD, LIGHTING_SHADER_AP_CLOUD_HDR, LIGHTING_SHADER_AP_SHADOW_CLOUD, LIGHTING_SHADER_AP_SHADOW_CLOUD_HDR,
];

const BOOLS = [false, true];

/** 四开关全组合。 */
const COMBOS: Array<[boolean, boolean, boolean, boolean]> = [];
for (const hdr of BOOLS) for (const shadow of BOOLS) for (const cloud of BOOLS) for (const aerial of BOOLS) {
  COMBOS.push([hdr, shadow, cloud, aerial]);
}

type AdvancedMode = boolean | LightingAdvancedOptions;
const ADVANCED_MODES: Array<{ mode: AdvancedMode; localLights: boolean; ssao: boolean }> = [
  { mode: true, localLights: true, ssao: false },
  { mode: { ssao: true }, localLights: false, ssao: true },
  { mode: { localLights: true, ssao: true }, localLights: true, ssao: true },
];

// ── 1. selectLightingShader：零回归 + 高级变体 ─────────────────────────────────

describe('selectLightingShader：4 参数 16 变体逐字节零回归', () => {
  it('16 个既有导出常量都以对应尾段结束（尾段副本正确，后续 coreOf 可信）', () => {
    expect(LIGHTING_SHADER.endsWith(TAIL_LDR)).toBe(true);
    expect(LIGHTING_SHADER_HDR.endsWith(TAIL_HDR)).toBe(true);
    expect(LIGHTING_SHADER_AP_SHADOW_CLOUD.endsWith(TAIL_LDR)).toBe(true);
    expect(LIGHTING_SHADER_AP_SHADOW_CLOUD_HDR.endsWith(TAIL_HDR)).toBe(true);
  });

  it('4 参数 16 组合返回值 = 既有导出常量（同一引用）', () => {
    for (const [hdr, shadow, cloud, aerial] of COMBOS) {
      expect(selectLightingShader(hdr, shadow, cloud, aerial)).toBe(EXPECT_BASE(hdr, shadow, cloud, aerial));
    }
  });

  it('第 5 参缺省 / false / {两者皆 false} / {} 都回到原变体', () => {
    for (const [hdr, shadow, cloud, aerial] of COMBOS) {
      const base = EXPECT_BASE(hdr, shadow, cloud, aerial);
      expect(selectLightingShader(hdr, shadow, cloud, aerial, false)).toBe(base);
      expect(selectLightingShader(hdr, shadow, cloud, aerial, { localLights: false, ssao: false })).toBe(base);
      expect(selectLightingShader(hdr, shadow, cloud, aerial, {})).toBe(base);
    }
  });

  it('原 16 变体不含任何局部光 / SSAO 痕迹', () => {
    expect(BASE_VARIANTS).toHaveLength(16);
    for (const s of BASE_VARIANTS) {
      expect(s).not.toContain('@binding(8)');
      expect(s).not.toContain('@binding(9)');
      expect(s).not.toContain('@binding(10)');
      expect(s).not.toContain('evaluateLocalLightsWGSL');
      expect(s).not.toContain('ssaoTex');
      expect(s).not.toContain('gAmbientOcclusion');
    }
  });
});

describe('selectLightingShader：第 5 参高级变体（局部光 / SSAO）', () => {
  const B = LIGHTING_GROUP3_BINDINGS;

  it('binding 分配表：组 3 = 云影 0-2 / AP 4-7 / 局部光 8 / SSAO 9-10 / PBR 11，互不重叠且都 < 16', () => {
    const all = Object.values(B);
    expect(new Set(all).size).toBe(all.length);
    expect(B).toEqual({
      cloudUbo: 0, cloudTex: 1, cloudSampler: 2,
      aerialUbo: 4, aerialTex: 5, aerialSampler: 6, aerialAtmoUbo: 7,
      localLightsUbo: 8, ssaoTex: 9, ssaoSampler: 10,
      pbrParamsUbo: 11,
    });
  });

  it('第 5 参 = true：返回的着色器含 @group(3) @binding(8)，不含 SSAO 的 9/10', () => {
    for (const [hdr, shadow, cloud, aerial] of COMBOS) {
      const src = selectLightingShader(hdr, shadow, cloud, aerial, true);
      expect(src).toContain('@group(3) @binding(8) var<uniform> localLights : LocalLightBlock;');
      expect(src).not.toContain('@binding(9)');
      expect(src).not.toContain('@binding(10)');
    }
  });

  it('{ ssao: true }：含 binding 9/10 不含 8；{ localLights: true, ssao: true }：含 8/9/10', () => {
    for (const [hdr, shadow, cloud, aerial] of COMBOS) {
      const ssaoOnly = selectLightingShader(hdr, shadow, cloud, aerial, { ssao: true });
      expect(ssaoOnly).toContain('@group(3) @binding(9) var ssaoTex     : texture_2d<f32>;');
      expect(ssaoOnly).toContain('@group(3) @binding(10) var ssaoSampler : sampler;');
      expect(ssaoOnly).not.toContain('@binding(8)');
      const both = selectLightingShader(hdr, shadow, cloud, aerial, { localLights: true, ssao: true });
      expect(both).toContain('@binding(8)');
      expect(both).toContain('@binding(9)');
      expect(both).toContain('@binding(10)');
    }
  });

  it('48 个新变体（16 × 局部光 / SSAO / 二者）两两不同，且都不等于任一原变体', () => {
    const all: string[] = [];
    for (const { mode } of ADVANCED_MODES) {
      for (const [hdr, shadow, cloud, aerial] of COMBOS) {
        all.push(selectLightingShader(hdr, shadow, cloud, aerial, mode));
      }
    }
    expect(all).toHaveLength(48);
    expect(new Set(all).size).toBe(48);
    for (const s of all) {
      for (const b of BASE_VARIANTS) expect(s).not.toBe(b);
    }
  });

  it('高级变体 = 原变体核心 + 注入 + 同一尾段（零漂移，逐字节）', () => {
    for (const { mode, localLights, ssao } of ADVANCED_MODES) {
      for (const [hdr, shadow, cloud, aerial] of COMBOS) {
        const base = EXPECT_BASE(hdr, shadow, cloud, aerial);
        let core = coreOf(base, hdr);
        if (localLights) core = injectLocalLightCore(core);
        if (ssao) core = injectSsaoCore(core);
        expect(selectLightingShader(hdr, shadow, cloud, aerial, mode)).toBe(core + tailOf(hdr));
      }
    }
  });

  it('惰性缓存：同参二次调用返回同一字符串引用', () => {
    const a1 = selectLightingShader(false, true, false, true, { localLights: true, ssao: true });
    const a2 = selectLightingShader(false, true, false, true, { localLights: true, ssao: true });
    expect(a2).toBe(a1);
    expect(a1).not.toBe(selectLightingShader(false, true, false, true));
  });
});

// ── 2. 注入函数：锚点、配平、链式组合、守卫 ──────────────────────────────────

describe('injectLocalLightCore / injectSsaoCore', () => {
  it('局部光注入：花括号配平、含半球光 / 聚光锥 smoothstep / 矩形面 / binding 8，累加在地表下限之前', () => {
    const core = injectLocalLightCore(coreOf(LIGHTING_SHADER, false));
    const out = core + TAIL_LDR; // fs_main 的收尾 `}` 在尾段里：配平按完整变体检查
    expect(braceBalanced(out)).toBe(true);
    expect(out).toContain('@group(3) @binding(8) var<uniform> localLights : LocalLightBlock;');
    expect(out).toContain('block.hemiSky.rgb');
    expect(out).toContain('block.hemiGround.rgb');
    expect(out).toContain('smoothstep(llS3.z, llS3.y, llCosA)');   // 聚光内外锥
    expect(out).toContain('localLightRectRight');                  // 矩形面光源最近点投影
    expect(out).toContain('computeLocalLightAtten');               // 平滑窗衰减
    expect(out).toContain('pow(llNdotH, 32.0)');                   // Blinn-Phong 高光（可选）
    // 累加语句在地表下限块之前（下限只抬不降，不吞局部光贡献）
    const acc = out.indexOf('color += evaluateLocalLightsWGSL(worldPos, normal, viewDir, albedo, localLights, gAmbientOcclusion, gGlobeSpecScale);');
    const floor = out.indexOf('  if (isGlobe) {\n    color = max(color, albedo * vec3<f32>(0.3));');
    expect(acc).toBeGreaterThan(0);
    expect(floor).toBeGreaterThan(acc);
    expect(out.match(/var<private> gAmbientOcclusion : f32 = 1\.0;/g)).toHaveLength(1);
    // 模块声明顺序：局部光模块 → gAmbientOcclusion → fs_main
    expect(out.indexOf('var<uniform> localLights : LocalLightBlock;'))
      .toBeLessThan(out.indexOf('var<private> gAmbientOcclusion : f32 = 1.0;'));
    expect(out.indexOf('var<private> gAmbientOcclusion : f32 = 1.0;')).toBeLessThan(out.indexOf('@fragment'));
    // 只开局部光：方向光环境光行不变（AO 恒 1 无需乘）
    expect(out).toContain('  let ambient = albedo * light.ambientIntensity;');
  });

  it('SSAO 注入：环境光行乘 AO、直射不动、累加器之前采样 + 预览早退', () => {
    const out = injectSsaoCore(coreOf(LIGHTING_SHADER_HDR, true)) + TAIL_HDR;
    expect(braceBalanced(out)).toBe(true);
    expect(out).toContain('@group(3) @binding(9) var ssaoTex     : texture_2d<f32>;');
    expect(out).toContain('@group(3) @binding(10) var ssaoSampler : sampler;');
    expect(out).toContain('  let ambient = albedo * light.ambientIntensity * gAmbientOcclusion;');
    expect(out).not.toContain('  let ambient = albedo * light.ambientIntensity;');
    // 方向光直射（diffuse + specular）不乘 AO
    expect(out).toContain('let diffuse = albedo * NdotL;');
    expect(out).toContain('return (diffuse + specular) * light.color.rgb + ambient;');
    // 采样在光照累加器声明之前；预览早退（直接 return，先于任何色调映射）
    const sample = out.indexOf('let ssaoSample = textureSampleLevel(ssaoTex, ssaoSampler, texCoord, 0.0);');
    const preview = out.indexOf('    return vec4<f32>(vec3<f32>(ssaoSample.r), 1.0);');
    const color = out.indexOf('  var color = vec3<f32>(0.0);');
    expect(sample).toBeGreaterThan(0);
    expect(preview).toBeGreaterThan(sample);
    expect(color).toBeGreaterThan(preview);
    expect(out.match(/var<private> gAmbientOcclusion : f32 = 1\.0;/g)).toHaveLength(1);
    // 半球光（若同开局部光）经 gAmbientOcclusion 被 AO 缩放：两个注入共用同一声明
    const both = injectLocalLightCore(injectSsaoCore(coreOf(LIGHTING_SHADER, false))) + TAIL_LDR;
    expect(both).toContain('localLights, gAmbientOcclusion, gGlobeSpecScale);');
    expect(both.match(/var<private> gAmbientOcclusion : f32 = 1\.0;/g)).toHaveLength(1);
  });

  it('对未激活变体的源串无影响：注入函数被调用过后既有 16 常量逐字节不变', () => {
    injectLocalLightCore(coreOf(LIGHTING_SHADER, false));
    injectSsaoCore(coreOf(LIGHTING_SHADER, false));
    injectSsaoCore(injectLocalLightCore(coreOf(LIGHTING_SHADER, false)));
    injectLocalLightCore(injectSsaoCore(coreOf(LIGHTING_SHADER, false)));
    expect(selectLightingShader(true, true, true, true)).toBe(LIGHTING_SHADER_AP_SHADOW_CLOUD_HDR);
    expect(LIGHTING_SHADER).not.toContain('localLights');
    expect(LIGHTING_SHADER_AP_SHADOW_CLOUD_HDR).not.toContain('gAmbientOcclusion');
  });

  it('injectLocalLightCore / injectSsaoCore 彼此可交换（结果逐字节相同，局部光模块恒在 SSAO 模块之前）', () => {
    const base = coreOf(LIGHTING_SHADER, false);
    const ls = injectSsaoCore(injectLocalLightCore(base));
    const sl = injectLocalLightCore(injectSsaoCore(base));
    expect(sl).toBe(ls);
    const localIdx = ls.indexOf('var<uniform> localLights : LocalLightBlock;');
    const ssaoIdx = ls.indexOf('@group(3) @binding(9) var ssaoTex');
    const occlIdx = ls.indexOf('var<private> gAmbientOcclusion : f32 = 1.0;');
    expect(localIdx).toBeGreaterThan(0);
    expect(ssaoIdx).toBeGreaterThan(localIdx);
    expect(occlIdx).toBeGreaterThan(ssaoIdx);
    expect(ls.indexOf('@fragment')).toBeGreaterThan(occlIdx);
  });

  it('与 CSSM / 云影 / AP 任意先后链式组合：合法的 60 种调用顺序全部过守卫；CSSM 晚于云影的 60 种按既有约束抛错', () => {
    // 既有三个注入函数各自「紧贴 fs_main 之前」插入，模块排列随调用顺序而变（既有行为）；
    // 这里不断言字节相同，只断言每种合法顺序的产物都合法且各方锚点全部命中。
    // 既有约束（injectCloudShadowCore 的锚点二选一）：云影可链在 CSSM 之后，CSSM 不能链在
    // 云影之后——后者按既有设计抛错，与局部光 / SSAO 无关。
    const base = coreOf(LIGHTING_SHADER, false);
    const injectors = [injectShadowCore, injectCloudShadowCore, injectAPCore, injectLocalLightCore, injectSsaoCore];
    const permutations: number[][] = [];
    const permute = (arr: number[], cur: number[]) => {
      if (arr.length === 0) { permutations.push(cur); return; }
      arr.forEach((x, i) => permute([...arr.slice(0, i), ...arr.slice(i + 1)], [...cur, x]));
    };
    permute([0, 1, 2, 3, 4], []);
    expect(permutations).toHaveLength(120);
    const bad: string[] = [];
    let legal = 0;
    let rejected = 0;
    for (const order of permutations) {
      const label = `order ${order.join('')}`;
      const cssmAfterCloud = order.indexOf(0) > order.indexOf(1);
      const run = (): string => {
        let out = base;
        for (const idx of order) out = injectors[idx](out);
        return out;
      };
      if (cssmAfterCloud) {
        expect(run, label).toThrow(/anchors drifted/);
        rejected++;
        continue;
      }
      legal++;
      const out = run();
      bad.push(...wgslGuard(out, label));
      if (!braceBalanced(out + TAIL_LDR)) bad.push(`${label} 花括号不配平`);
      for (const [name, needle] of [
        // wave3-shadow S3：接收点改为深度重建的相机相对位置 relEye（签名 px, relEye, normal, viewDist）
        ['CSSM 循环', 'cssmShadowFactor(in.pos.xy, relEye, normal, viewDist)'],
        ['云影', 'cloudShadowFactor(worldPos)'],
        ['AP 雾', 'if (aerialParams.strength > 0.0) {'],
        ['局部光累加', 'color += evaluateLocalLightsWGSL('],
        ['SSAO 采样', 'gAmbientOcclusion = ssaoSample.r;'],
        ['AO 乘环境光', 'light.ambientIntensity * gAmbientOcclusion;'],
      ] as const) {
        if (!out.includes(needle)) bad.push(`${label} 缺 ${name}`);
      }
      if ((out.match(/var<private> gAmbientOcclusion : f32 = 1\.0;/g) ?? []).length !== 1) bad.push(`${label} gAmbientOcclusion 声明数 ≠ 1`);
      if ((out.match(/@fragment/g) ?? []).length !== 1) bad.push(`${label} @fragment 数 ≠ 1`);
      // 局部光 / SSAO 两个模块的相对顺序与调用顺序无关：局部光恒在 SSAO 之前
      expect(out.indexOf('var<uniform> localLights : LocalLightBlock;'), label)
        .toBeLessThan(out.indexOf('@group(3) @binding(9) var ssaoTex'));
    }
    expect([legal, rejected]).toEqual([60, 60]);
    expect(bad, bad.join('\n')).toEqual([]);
  });

  it('锚点漂移 / 重复注入抛错（禁止静默产出错误 shader）', () => {
    const core = coreOf(LIGHTING_SHADER, false);
    expect(() => injectLocalLightCore('fn fs_main() {}')).toThrow(/anchors drifted/);
    expect(() => injectSsaoCore('fn fs_main() {}')).toThrow(/anchors drifted/);
    expect(() => injectSsaoCore(core.replace('  var color = vec3<f32>(0.0);', '  var color = vec3<f32>(1.0);')))
      .toThrow(/anchors drifted/);
    expect(() => injectLocalLightCore(injectLocalLightCore(core))).toThrow(/already injected/);
    expect(() => injectSsaoCore(injectSsaoCore(core))).toThrow(/already injected/);
  });

  it('48 个新变体 + SsaoShader 两个模块过 WGSL 静态守卫且花括号配平', () => {
    const bad: string[] = [];
    let n = 0;
    for (const { mode } of ADVANCED_MODES) {
      for (const [hdr, shadow, cloud, aerial] of COMBOS) {
        const src = selectLightingShader(hdr, shadow, cloud, aerial, mode);
        bad.push(...wgslGuard(src, `LIGHTING[${n}]`));
        if (!braceBalanced(src)) bad.push(`LIGHTING[${n}] 花括号不配平`);
        n++;
      }
    }
    for (const [label, src] of [['SSAO_AO_WGSL', SSAO_AO_WGSL], ['SSAO_DENOISE_WGSL', SSAO_DENOISE_WGSL]] as const) {
      bad.push(...wgslGuard(src, label));
      if (!braceBalanced(src)) bad.push(`${label} 花括号不配平`);
    }
    expect(bad, bad.join('\n')).toEqual([]);
  });

  it('守卫自检：能捕获漏拼 / 未定义常量 / 重定义 / let 重赋值 / 保留字的历史坏模式', () => {
    expect(scanUnresolvedCalls('fn a() { let h = skyHash13(vec3f(1.0)); }')).toHaveLength(1);
    expect(scanUnresolvedCalls('fn skyHash13(p: vec3f) -> f32 { return p.x; } fn a() { let h = skyHash13(vec3f(1.0)); }')).toHaveLength(0);
    expect(scanUnresolvedConsts('let v = viewH * ATMO_RG;')).toEqual(['引用大写常量 "ATMO_RG" 无声明']);
    expect(scanUnresolvedConsts('const ATMO_RG: f32 = 6360.0;\nlet v = ATMO_RG;')).toEqual([]);
    expect(scanDuplicateDefs('fn a() {}\nfn a() {}')).toHaveLength(1);
    expect(scanLetReassign('fn a() {\n  let q = 1.0;\n  q += 2.0;\n}')).toHaveLength(1);
    expect(scanLetReassign('fn a() {\n  var q = 1.0;\n  q += 2.0;\n}')).toHaveLength(0);
    expect(scanReservedDecls('let target = 1.0;')).toHaveLength(1);
    expect(scanReservedDecls('let refAxis = 1.0;')).toHaveLength(0);
    expect(braceBalanced('fn a() { if (x) { } }')).toBe(true);
    expect(braceBalanced('fn a() { if (x) { }')).toBe(false);
  });

  it('SSAO WGSL 源串契约：uv → NDC 竖直翻转、相机 UBO 钉 @align(16)、textureLoad 读 GBuffer、无 discard', () => {
    for (const src of [SSAO_AO_WGSL, SSAO_DENOISE_WGSL]) {
      expect(src).toContain('out.pos = vec4<f32>(uvs[vid].x * 2.0 - 1.0, 1.0 - uvs[vid].y * 2.0, 0.0, 1.0);');
      expect(src).toContain('@align(16) nearFar : vec2<f32>');
      expect(src).toContain('textureLoad(');
      expect(src).not.toContain('discard');
    }
    expect(SSAO_AO_WGSL).toContain('vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - 0.5 * ndc.y)');         // NDC y 翻转
    expect(SSAO_AO_WGSL).toContain('texture_depth_2d');                                         // 深度纹理精确重建视图位置
    expect(SSAO_AO_WGSL).toContain(`array<vec4<f32>, ${SSAO_KERNEL_SAMPLES}>`);                 // 核长度字面量（布局守卫）
    expect(SSAO_AO_WGSL).toContain('px % 4');                                                   // 4×4 噪声平铺
    expect(SSAO_DENOISE_WGSL).toContain('return vec4<f32>(ao, preview, 0.0, 1.0);');            // R = AO、G = 预览标志
    expect(SSAO_DENOISE_WGSL).toContain('pow(max(dot(nQ, cN), 0.0), ssaoDenoiseParams.cfg.y)');
  });
});

// ── 3. LightingPass 接线（mock device）────────────────────────────────────────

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

const SHADOW_SRC = {
  ubo: { label: 'shadowUbo' },
  textureView: { label: 'shadowTex' },
  comparisonSampler: { label: 'shadowCmp' },
} as unknown as ShadowReceiverBinding;

const LOCAL_UBO = { label: 'Scene.LocalLightUBO' } as unknown as GPUBuffer;
const AO_VIEW = { label: 'SsaoPass.AOView' } as unknown as GPUTextureView;
const AO_SAMPLER = { label: 'SsaoPass.LinearClamp' } as unknown as GPUSampler;

describe('LightingPass 局部光 / SSAO 接线（mock device）', () => {
  it('默认关闭：与改动前一致（原变体 + 2 组布局 + execute 只绑组 0/1，不建占位组）；BGL1 恒含 [0..6]（4 深度 + 5/6 材质/自发光）', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.setLocalLights(null);   // 未接时早退
    pass.setSsaoSource(null);
    pass.prepare();
    expect(h.modules[h.modules.length - 1].code).toBe(LIGHTING_SHADER);
    expect(lastLayout(h).bindGroupLayouts).toHaveLength(2);
    expect(lastLayout(h).bindGroupLayouts[1].entries.map((e) => e.binding)).toEqual([0, 1, 2, 3, 4, 5, 6]);
    expect(h.bgls.some((b) => b.label === 'Lighting.BGL2Placeholder')).toBe(false);

    const { encoder, renderPasses } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView, 1.0);
    expect(renderPasses[0].setBindGroup).toHaveBeenCalledTimes(2);
    expect(renderPasses[0].setBindGroup.mock.calls.map((c) => c[0])).toEqual([0, 1]);
    expect(renderPasses[0].draw).toHaveBeenCalledWith(3);
  });

  it('激活局部光（无阴影）：pipeline layout 恰好 4 组，索引 2 为空占位 BGL，BGL3 含 binding 8 不含 9/10', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.setLocalLights(LOCAL_UBO);

    const layout = lastLayout(h);
    expect(layout.bindGroupLayouts).toHaveLength(4);
    expect(layout.bindGroupLayouts[2].label).toBe('Lighting.BGL2Placeholder');
    expect(layout.bindGroupLayouts[2].entries).toEqual([]);
    const bgl3 = layout.bindGroupLayouts[3];
    expect(bgl3.label).toBe('Lighting.BGL3');
    expect(bglBindings(bgl3)).toEqual([8]);
    expect(bgl3.entries[0]).toMatchObject({
      binding: 8,
      visibility: STAGE_FRAGMENT,
      buffer: { type: 'uniform', minBindingSize: LOCAL_LIGHT_UBO_BYTES },
    });

    const bg3 = h.bindGroups[h.bindGroups.length - 1];
    expect(bg3.label).toBe('Lighting.BG3');
    expect(bg3.layout).toBe(bgl3);
    expect(bg3.entries).toEqual([{ binding: 8, resource: { buffer: LOCAL_UBO } }]);

    expect(h.modules[h.modules.length - 1].code).toBe(selectLightingShader(false, false, false, false, true));

    const { encoder, renderPasses } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView, 1.0);
    const calls = renderPasses[0].setBindGroup.mock.calls;
    expect(calls.map((c) => c[0])).toEqual([0, 1, 2, 3]);
    expect(calls[2][1].label).toBe('Lighting.BG2Placeholder');   // 占位组 2：group 3 才落在索引 3
    expect(calls[3][1]).toBe(bg3);

    // 同一引用重复传入零开销早退（管线不重建）
    const pipelinesBefore = h.renderPipelines.length;
    pass.setLocalLights(LOCAL_UBO);
    expect(h.renderPipelines.length).toBe(pipelinesBefore);
  });

  it('再开 SSAO：BGL3 = [8, 9, 10]，BG3 = buffer + view + sampler，着色器含 8/9/10；换壳不重建', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.setLocalLights(LOCAL_UBO);
    pass.setSsaoSource({ view: AO_VIEW, sampler: AO_SAMPLER });

    const layout = lastLayout(h);
    expect(layout.bindGroupLayouts).toHaveLength(4);
    const bgl3 = layout.bindGroupLayouts[3];
    expect(bglBindings(bgl3)).toEqual([8, 9, 10]);
    expect(bgl3.entries[1].texture?.sampleType).toBe('float');
    expect(bgl3.entries[2].sampler?.type).toBe('filtering');
    const bg3 = h.bindGroups[h.bindGroups.length - 1];
    expect(bg3.entries.map((e) => e.binding)).toEqual([8, 9, 10]);
    expect(bg3.entries[1].resource).toBe(AO_VIEW);
    expect(bg3.entries[2].resource).toBe(AO_SAMPLER);
    expect(h.modules[h.modules.length - 1].code)
      .toBe(selectLightingShader(false, false, false, false, { localLights: true, ssao: true }));

    // 工厂每帧返回新包装对象但 view / sampler 身份未变 → 仅换壳，不重建管线
    const pipelinesBefore = h.renderPipelines.length;
    pass.setSsaoSource({ view: AO_VIEW, sampler: AO_SAMPLER });
    expect(h.renderPipelines.length).toBe(pipelinesBefore);
    // view 身份变化（AO 纹理重建）→ 重建
    pass.setSsaoSource({ view: { label: 'new' } as unknown as GPUTextureView, sampler: AO_SAMPLER });
    expect(h.renderPipelines.length).toBe(pipelinesBefore + 1);
  });

  it('只开 SSAO（无局部光）：BGL3 = [9, 10]，着色器不含 binding 8', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.setSsaoSource({ view: AO_VIEW, sampler: AO_SAMPLER });
    const layout = lastLayout(h);
    expect(layout.bindGroupLayouts).toHaveLength(4);
    expect(bglBindings(layout.bindGroupLayouts[3])).toEqual([9, 10]);
    expect(h.modules[h.modules.length - 1].code).toBe(selectLightingShader(false, false, false, false, { ssao: true }));
  });

  it('阴影开启 + 局部光：4 组且索引 2 是真实 CSSM BGL（不建占位）', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.setShadowSource(SHADOW_SRC);
    pass.setLocalLights(LOCAL_UBO);
    const layout = lastLayout(h);
    expect(layout.bindGroupLayouts).toHaveLength(4);
    expect(layout.bindGroupLayouts[2].label).toBe('Lighting.BGL2');
    expect(bglBindings(layout.bindGroupLayouts[2])).toEqual([0, 1, 2]);
    expect(h.bgls.some((b) => b.label === 'Lighting.BGL2Placeholder')).toBe(false);
    expect(h.modules[h.modules.length - 1].code).toBe(selectLightingShader(false, true, false, false, true));

    const { encoder, renderPasses } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView, 1.0);
    const calls = renderPasses[0].setBindGroup.mock.calls;
    expect(calls.map((c) => c[0])).toEqual([0, 1, 2, 3]);
    expect(calls[2][1].label).toBe('Lighting.BG2');
  });

  it('全开（HDR + 阴影 + 云影 + AP + 局部光 + SSAO）：BGL3 = 激活并集 [0,1,2,4,5,6,7,8,9,10]，恰好 4 组', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'rgba16float');
    pass.setHdrOutput(true);
    pass.setShadowSource(SHADOW_SRC);
    pass.setCloudShadowSource(CLOUD_SRC);
    pass.setAerialSource(AERIAL_SRC);
    pass.setLocalLights(LOCAL_UBO);
    pass.setSsaoSource({ view: AO_VIEW, sampler: AO_SAMPLER });
    const layout = lastLayout(h);
    expect(layout.bindGroupLayouts).toHaveLength(4);
    expect(bglBindings(layout.bindGroupLayouts[3])).toEqual([0, 1, 2, 4, 5, 6, 7, 8, 9, 10]);
    const bg3 = h.bindGroups[h.bindGroups.length - 1];
    expect(bg3.entries.map((e) => e.binding)).toEqual([0, 1, 2, 4, 5, 6, 7, 8, 9, 10]);
    expect(h.modules[h.modules.length - 1].code).toBe(selectLightingShader(true, true, true, true, { localLights: true, ssao: true }));
    expect(fragmentTargetFormat(h.renderPipelines[h.renderPipelines.length - 1])).toBe('rgba16float');
  });

  it('摘除：回到原双组管线与原变体，execute 不再绑组 2/3', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.setLocalLights(LOCAL_UBO);
    pass.setSsaoSource({ view: AO_VIEW, sampler: AO_SAMPLER });
    pass.setSsaoSource(null);
    pass.setLocalLights(null);
    expect(lastLayout(h).bindGroupLayouts).toHaveLength(2);
    expect(h.modules[h.modules.length - 1].code).toBe(LIGHTING_SHADER);
    const { encoder, renderPasses } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView, 1.0);
    expect(renderPasses[0].setBindGroup.mock.calls.map((c) => c[0])).toEqual([0, 1]);
  });

  it('云影单独（阴影未开）同样补占位组 2（2026-12-06 C1 修复：原 3 组布局让着色器的 @group(3) 越界、管线创建即炸）；云影 + 局部光、阴影未开 → 4 组（占位组 2）', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.setCloudShadowSource(CLOUD_SRC);
    const cloudOnly = lastLayout(h);
    expect(cloudOnly.bindGroupLayouts).toHaveLength(4); // 索引 2 = 空占位，group 3 才落在索引 3
    expect(cloudOnly.bindGroupLayouts[2].label).toBe('Lighting.BGL2Placeholder');
    expect(cloudOnly.bindGroupLayouts[2].entries).toEqual([]);
    expect(bglBindings(cloudOnly.bindGroupLayouts[3])).toEqual([0, 1, 2]);
    pass.setLocalLights(LOCAL_UBO);
    const layout = lastLayout(h);
    expect(layout.bindGroupLayouts).toHaveLength(4);
    expect(layout.bindGroupLayouts[2].label).toBe('Lighting.BGL2Placeholder');
    expect(bglBindings(layout.bindGroupLayouts[3])).toEqual([0, 1, 2, 8]);
  });
});

// ── 4. SSAO 纯函数 + SsaoPass ─────────────────────────────────────────────────

describe('SSAO 纯函数', () => {
  it('generateSsaoKernel(32)：确定性、32 样本、上半球单位球内、载荷 = SsaoKernel UBO；generateSsaoNoise(4)：16 个单位旋转向量', () => {
    const k1 = generateSsaoKernel(SSAO_KERNEL_SAMPLES, 42);
    expect(Array.from(k1)).toEqual(Array.from(generateSsaoKernel(SSAO_KERNEL_SAMPLES, 42)));
    expect(k1).toHaveLength(SSAO_KERNEL_SAMPLES * 4);
    expect(k1.byteLength).toBe(SSAO_KERNEL_UBO_BYTES);
    for (let i = 0; i < SSAO_KERNEL_SAMPLES; i++) {
      const x = k1[i * 4], y = k1[i * 4 + 1], z = k1[i * 4 + 2];
      expect(z).toBeGreaterThanOrEqual(0);
      expect(z).toBeLessThan(1);
      const mag = Math.hypot(x, y, z);
      expect(mag).toBeGreaterThan(0);
      expect(mag).toBeLessThanOrEqual(1.0001);
      expect(k1[i * 4 + 3]).toBe(0);
    }
    const n = generateSsaoNoise(4, 1337);
    expect(n).toHaveLength(4 * 4 * 4);
    for (let i = 0; i < 16; i++) {
      expect(Math.hypot(n[i * 4], n[i * 4 + 1])).toBeCloseTo(1, 5);
      expect(n[i * 4 + 2]).toBe(0);
    }
  });

  it('ssaoViewTransform：只用 viewMatrix 前三列的旋转（平移列不参与）；相机正前方落在 −z', () => {
    const eye = new Cartesian3(0.3, -0.2, 0.9);
    const target = new Cartesian3(0, 0, 1);
    const view = Matrix4.lookAt(eye, target, new Cartesian3(0, 0, 1), new Matrix4()).values;
    const rel: [number, number, number] = [0.01, -0.02, 0.005];
    const got = ssaoViewTransform(rel, view);
    expect(got[0]).toBeCloseTo(view[0] * rel[0] + view[4] * rel[1] + view[8] * rel[2], 12);
    expect(got[1]).toBeCloseTo(view[1] * rel[0] + view[5] * rel[1] + view[9] * rel[2], 12);
    expect(got[2]).toBeCloseTo(view[2] * rel[0] + view[6] * rel[1] + view[10] * rel[2], 12);
    // 平移列被改动不影响结果（旋转部分独立）
    const v2 = Float32Array.from(view);
    v2[12] = 5; v2[13] = -7; v2[14] = 9;
    expect(Array.from(ssaoViewTransform(rel, v2))).toEqual(Array.from(got));
    // 相机正前方（rel 沿视线）落在 −z（右手系看 −z），x / y 分量为 0
    const fwd = Cartesian3.normalize(Cartesian3.subtract(target, eye, new Cartesian3()), new Cartesian3());
    const ahead = ssaoViewTransform([fwd.x * 0.01, fwd.y * 0.01, fwd.z * 0.01], view);
    expect(ahead[2]).toBeCloseTo(-0.01, 9);
    expect(Math.hypot(ahead[0], ahead[1])).toBeLessThan(1e-9);
  });

  it('ssaoProjectToUv：视轴中心落屏心、x 向右、y 翻转、视场边界、相机背后 w ≤ 0', () => {
    // fovy 90° → f = 1；aspect 2 → 横向 ndc.x = 0.5·x/|z|（横向半视场 = atan(2)），纵向 ndc.y = y/|z|
    const proj = Matrix4.perspective(Math.PI / 2, 2, 1, 100, new Matrix4()).values;
    const center = ssaoProjectToUv([0, 0, -5], proj);
    expect(center.u).toBeCloseTo(0.5, 6);
    expect(center.v).toBeCloseTo(0.5, 6);
    expect(center.w).toBeCloseTo(5, 6);                               // clip.w = 视轴深度
    const right = ssaoProjectToUv([2.5, 0, -5], proj);                // ndc.x = 0.25 → u 0.625
    expect(right.u).toBeCloseTo(0.625, 6);
    expect(right.v).toBeCloseTo(0.5, 6);
    const left = ssaoProjectToUv([-2.5, 0, -5], proj);                // 对称落在左半屏
    expect(left.u).toBeCloseTo(0.375, 6);
    const up = ssaoProjectToUv([0, 2.5, -5], proj);                   // ndc.y = 0.5 → v = 0.25（NDC 上半屏 = 纹理 v 小）
    expect(up.v).toBeCloseTo(0.25, 6);
    expect(ssaoProjectToUv([10, 0, -5], proj).u).toBeCloseTo(1, 6);   // 右视场边界（x = aspect·tan(fov/2)·|z|）
    expect(ssaoProjectToUv([0, 5, -5], proj).v).toBeCloseTo(0, 6);    // 上视场边界
    const behind = ssaoProjectToUv([0, 0, 5], proj);                  // 相机背后
    expect(behind.w).toBeLessThanOrEqual(0);
    expect(Number.isNaN(behind.u)).toBe(true);
  });

  it('ssaoTangentFrame：T ⟂ N、|T| = 1、B = N × T；退化不产生 NaN；零法线返回 null', () => {
    const f0 = ssaoTangentFrame([0, 0, 1], 0)!;
    expect(f0.t[0]).toBeCloseTo(1, 12);
    expect(Math.hypot(f0.t[1], f0.t[2])).toBeLessThan(1e-12);
    expect(f0.b[1]).toBeCloseTo(1, 12);
    expect(Math.hypot(f0.b[0], f0.b[2])).toBeLessThan(1e-12);
    const f90 = ssaoTangentFrame([0, 0, 1], Math.PI / 2)!;
    expect(f90.t[1]).toBeCloseTo(1, 12);
    expect(f90.b[0]).toBeCloseTo(-1, 12);
    // 任意法线（未归一化的输入，函数内部归一）+ 角度：正交归一
    const nnRaw: [number, number, number] = [0.3, -0.5, 0.81];
    const nnMag = Math.hypot(...nnRaw);
    const nn = nnRaw.map((x) => x / nnMag) as [number, number, number];
    for (const a of [0.3, 1.1, 2.7, 4.9]) {
      const f = ssaoTangentFrame(nn, a)!;
      const dotNT = f.t[0] * nn[0] + f.t[1] * nn[1] + f.t[2] * nn[2];
      expect(Math.abs(dotNT)).toBeLessThan(1e-12);
      expect(Math.hypot(...f.t)).toBeCloseTo(1, 12);
      expect(Math.hypot(...f.b)).toBeCloseTo(1, 12);
      expect(f.b[0]).toBeCloseTo(nn[1] * f.t[2] - nn[2] * f.t[1], 12);
      expect(f.b[1]).toBeCloseTo(nn[2] * f.t[0] - nn[0] * f.t[2], 12);
      expect(f.b[2]).toBeCloseTo(nn[0] * f.t[1] - nn[1] * f.t[0], 12);
    }
    // randDir 与法线共线（法线 = (cos0, sin0, 0)，角 0）→ 零切线而非 NaN
    const degenerate = ssaoTangentFrame([1, 0, 0], 0)!;
    expect(degenerate.t.every(Number.isFinite)).toBe(true);
    expect(Math.hypot(...degenerate.t)).toBeLessThan(1e-5);
    expect(ssaoTangentFrame([0, 0, 0], 0)).toBeNull();
  });
});

describe('SsaoPass（mock device）', () => {
  it('prepare：UBO 尺寸 / 噪声纹理 / 采样器 / 两条管线幂等；execute：两个 render pass', () => {
    const h = makeHarness(320, 200);
    const ssao = new SsaoPass(h.ctx, makeGBufferFake());
    ssao.prepare();
    ssao.prepare(); // 幂等
    expect(h.buffers.map((b) => [b.label, b.size])).toEqual([
      ['SsaoPass.ParamsUBO', SSAO_PARAMS_UBO_BYTES],
      ['SsaoPass.KernelUBO', SSAO_KERNEL_UBO_BYTES],
      ['SsaoPass.DenoiseUBO', SSAO_DENOISE_PARAMS_UBO_BYTES],
      ['SsaoPass.CameraUBO', CAMERA_UBO_SIZE],
    ]);
    // 采样核 UBO 只写一次，载荷 = generateSsaoKernel(SSAO_KERNEL_SAMPLES)
    const kernelWrites = h.writes.filter((w) => w.label === 'SsaoPass.KernelUBO');
    expect(kernelWrites).toHaveLength(1);
    expect(Array.from(kernelWrites[0].f32)).toEqual(Array.from(generateSsaoKernel(SSAO_KERNEL_SAMPLES)));
    // 噪声纹理：4×4 rgba32float，行宽 256B 对齐上传，每行前 64B = generateSsaoNoise 的 (cos, sin, 0, 1)
    const noise = h.textures[0];
    expect(noise.desc.size).toEqual({ width: 4, height: 4 });
    expect(noise.desc.format).toBe('rgba32float');
    expect(h.writeTextures).toHaveLength(1);
    expect(h.writeTextures[0].bytesPerRow).toBe(256);
    const noiseSrc = generateSsaoNoise(4);
    for (let row = 0; row < 4; row++) {
      expect(Array.from(h.writeTextures[0].data.subarray(row * 64, row * 64 + 16)))
        .toEqual(Array.from(noiseSrc.subarray(row * 16, row * 16 + 16)));
    }
    expect(h.samplers[0]).toMatchObject({
      magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    });
    expect(h.renderPipelines.map((p) => p.label)).toEqual(['SsaoPass.AOPipeline', 'SsaoPass.DenoisePipeline']);
    // AO 组 1：gNormal(float) / gDepth(depth) / noise(unfilterable-float)；去噪组 1：rawAO(float) / gDepth(depth) / normal(float)
    expect(h.pipelineLayouts[0].bindGroupLayouts[1].entries.map((e) => e.texture?.sampleType))
      .toEqual(['float', 'depth', 'unfilterable-float']);
    expect(h.pipelineLayouts[1].bindGroupLayouts[1].entries.map((e) => e.texture?.sampleType))
      .toEqual(['float', 'depth', 'float']);
    expect(h.renderPipelines.map(fragmentTargetFormat)).toEqual([SSAO_RAW_FORMAT, SSAO_AO_FORMAT]);

    // RT 跟随 drawingBuffer
    const binding = ssao.binding!;
    expect(binding).not.toBeNull();
    const rts = h.textures.filter((t) => (t.desc.size as GPUExtent3DDict).width === 320);
    expect(rts.map((t) => t.desc.format)).toEqual([SSAO_RAW_FORMAT, SSAO_AO_FORMAT]);
    expect(rts.map((t) => t.desc.size)).toEqual([
      { width: 320, height: 200 }, { width: 320, height: 200 },
    ]);
    expect(binding.view).toBe(rts[1].views[0]);

    const { encoder, renderPasses } = makeEncoder();
    ssao.execute(encoder, undefined, 0);
    expect(renderPasses.map((p) => p.desc.label)).toEqual(['SSAO AO Pass', 'SSAO Denoise Pass']);
    for (const p of renderPasses) {
      expect(p.setBindGroup.mock.calls.map((c) => c[0])).toEqual([0, 1]);
      expect(p.draw).toHaveBeenCalledWith(3);
      expect(p.end).toHaveBeenCalledTimes(1);
    }
    // AO pass 写 raw，去噪 pass 写最终 AO
    const attachments = renderPasses.map((p) => (p.desc.colorAttachments as GPURenderPassColorAttachment[])[0]);
    expect(attachments[0].view).toBe(rts[0].views[0]);
    expect(attachments[1].view).toBe(binding.view);
  });

  it('UBO 写入：radius / bias 米 → 归一化（÷ EARTH_SCALE），preview 写入去噪 UBO；默认参数 = SSAO_DEFAULTS', () => {
    const h = makeHarness(320, 200);
    const ssao = new SsaoPass(h.ctx, makeGBufferFake());
    ssao.setOptions({ radius: 1000, intensity: 1.5, bias: 64, preview: true });
    ssao.updateCamera(new Camera());
    ssao.execute(makeEncoder().encoder, undefined, 0);
    const p = lastWrite(h, 'SsaoPass.ParamsUBO')!.f32;
    expect(p[0]).toBe(Math.fround(1000 / ES));   // UBO 是 f32：与 fround(f64 值) 逐位相等
    expect(p[1]).toBe(Math.fround(64 / ES));
    expect(p[2]).toBe(1.5); // setOptions 显式给的 intensity 原样写入（UBO 是 f32）
    expect(p[3]).toBe(SSAO_KERNEL_SAMPLES);
    expect(Array.from(p.subarray(4, 8))).toEqual([320, 200, Math.fround(1 / 320), Math.fround(1 / 200)]);
    const d = lastWrite(h, 'SsaoPass.DenoiseUBO')!.f32;
    expect(d[0]).toBe(Math.fround(SSAO_DEFAULTS.denoiseDepthSigma));
    expect(d[1]).toBe(SSAO_DEFAULTS.denoiseNormalPower);
    expect(d[2]).toBe(1); // preview
    expect(Array.from(d.subarray(4, 8))).toEqual([320, 200, Math.fround(1 / 320), Math.fround(1 / 200)]);
    // 相机 UBO 按 336B 布局写（含 RTC 尾段）
    const cam = lastWrite(h, 'SsaoPass.CameraUBO')!.f32;
    expect(cam.byteLength).toBe(CAMERA_UBO_SIZE);
    expect(Array.from(cam.subarray(52, 54))).toEqual([320, 200]); // viewportSize @208

    // 默认值 + 防御：负半径钳 0、强度上限 4、法线幂下限 0.5、非有限回退
    const h0 = makeHarness(64, 64);
    const fresh = new SsaoPass(h0.ctx, makeGBufferFake());
    fresh.execute(makeEncoder().encoder, undefined, 0);
    const p0 = lastWrite(h0, 'SsaoPass.ParamsUBO')!.f32;
    expect(p0[0]).toBe(Math.fround(SSAO_DEFAULTS.radiusM / ES));
    expect(p0[1]).toBe(Math.fround(SSAO_DEFAULTS.biasM / ES));
    expect(p0[2]).toBe(SSAO_DEFAULTS.intensity);
    expect(lastWrite(h0, 'SsaoPass.DenoiseUBO')!.f32[2]).toBe(0);

    ssao.setOptions({ radius: -5, intensity: 99, denoiseNormalPower: 0, denoiseDepthSigma: Number.NaN });
    ssao.execute(makeEncoder().encoder, undefined, 0);
    const p2 = lastWrite(h, 'SsaoPass.ParamsUBO')!.f32;
    expect(p2[0]).toBe(0);
    expect(p2[2]).toBe(4);
    const d2 = lastWrite(h, 'SsaoPass.DenoiseUBO')!.f32;
    expect(d2[0]).toBe(Math.fround(SSAO_DEFAULTS.denoiseDepthSigma));
    expect(d2[1]).toBe(0.5);
    expect(d2[2]).toBe(1); // 未改 preview → 保持
  });

  it('resize → 下一帧按 drawingBuffer 重建 RT（binding.view 身份变化）；GBuffer 纹理重建 → 采样 bind group 重建', () => {
    const h = makeHarness(320, 200);
    const ssao = new SsaoPass(h.ctx, makeGBufferFake());
    ssao.execute(makeEncoder().encoder, undefined, 0);
    const view0 = ssao.binding!.view;
    const bgBefore = h.bindGroups.length;
    // 同尺寸重复执行：不重建纹理、不重建 bind group
    ssao.execute(makeEncoder().encoder, undefined, 0);
    expect(ssao.binding!.view).toBe(view0);
    expect(h.bindGroups.length).toBe(bgBefore);
    expect(h.textures.filter((t) => t.desc.format === SSAO_RAW_FORMAT)).toHaveLength(1);

    // 画布改尺寸（Context.resize 已改 drawingBuffer）+ Scene.resize 转发
    const ctx = h.ctx as unknown as { drawingBufferWidth: number; drawingBufferHeight: number };
    ctx.drawingBufferWidth = 640;
    ctx.drawingBufferHeight = 360;
    ssao.resize(640, 360);
    ssao.execute(makeEncoder().encoder, undefined, 0);
    const view1 = ssao.binding!.view;
    expect(view1).not.toBe(view0);
    const raws = h.textures.filter((t) => t.desc.format === SSAO_RAW_FORMAT);
    expect(raws).toHaveLength(2);
    expect(raws[0].destroy).toHaveBeenCalledTimes(1); // 旧 RT 释放
    expect(raws[1].desc.size).toEqual({ width: 640, height: 360 });
    expect(ssao.binding!.sampler).toBe(ssao.binding!.sampler);
    const p = lastWrite(h, 'SsaoPass.ParamsUBO')!.f32;
    expect(Array.from(p.subarray(4, 8))).toEqual([640, 360, Math.fround(1 / 640), Math.fround(1 / 360)]);

    // GBuffer 纹理重建（view 身份变化）→ AO / 去噪的组 1 bind group 重建，组 0 不动
    const gb2 = makeGBufferFake();
    (ssao as unknown as { _gbufferPass: GBufferPass })._gbufferPass = gb2;
    const bgsBefore = h.bindGroups.length;
    ssao.execute(makeEncoder().encoder, undefined, 0);
    const added = h.bindGroups.slice(bgsBefore);
    expect(added.map((b) => b.label)).toEqual(['SsaoPass.AO.BG1', 'SsaoPass.Denoise.BG1']);
    expect(added[0].entries[1].resource).toBe(gb2.textures.depthView);
    expect(added[1].entries[2].resource).toBe(gb2.textures.normalView);
  });

  it('destroy：RT / 噪声纹理 / UBO 全部释放，binding 置空，此后 execute 不再分配（不复活）', () => {
    const h = makeHarness();
    const ssao = new SsaoPass(h.ctx, makeGBufferFake());
    ssao.execute(makeEncoder().encoder, undefined, 0);
    ssao.destroy();
    ssao.destroy(); // 幂等
    expect(ssao.binding).toBeNull();
    for (const t of h.textures) expect(t.destroy).toHaveBeenCalledTimes(1);
    for (const b of h.buffers) expect(b.destroyed).toBe(true);
    const buffersBefore = h.buffers.length;
    const { encoder, renderPasses } = makeEncoder();
    ssao.execute(encoder, undefined, 0);
    expect(h.buffers.length).toBe(buffersBefore);
    expect(renderPasses).toHaveLength(0);
  });
});

// ── 5. packUniformBuffer 布局 + 矩形面光源角编码 + CPU/GPU 同向 ─────────────────

describe('LocalLightManager.packUniformBuffer：字节布局不变 + GPU 侧还原', () => {
  it('头部 = (count, hemiEnabled, hemiIntensity, specularScale)；每盏 4×vec4 槽位语义不变', () => {
    const mgr = new LocalLightManager();
    mgr.hemisphere = new HemisphereLight({ skyColor: [0.3, 0.6, 0.9], groundColor: [0.2, 0.1, 0.05], intensity: 0.5 });
    mgr.specularScale = 0.25;
    mgr.add(new PointLight({ position: new Cartesian3(1, 2, 3), range: 10, intensity: 2, color: [1, 0.5, 0.25], decay: 1.5 }));
    mgr.add(new SpotLight({ position: new Cartesian3(4, 5, 6), direction: new Cartesian3(0, 0, -1), range: 20, intensity: 3, innerConeRad: 0.2, outerConeRad: 0.5 }));
    mgr.add(new RectAreaLight({ position: new Cartesian3(7, 8, 9), direction: new Cartesian3(0, 1, 0), width: 2, height: 1, range: 30, intensity: 4 }));
    const ubo = mgr.packUniformBuffer();
    expect(ubo.length).toBe(LOCAL_LIGHT_UBO_FLOATS);
    expect(LOCAL_LIGHT_UBO_BYTES % 16).toBe(0);
    expect(LOCAL_LIGHT_UBO_BYTES).toBe((12 + 16 * 16) * 4); // 头部 12 floats + 16 盏 × 16 floats = 1072 B = WGSL LocalLightBlock
    expect(Array.from(ubo.subarray(0, 4))).toEqual([3, 1, 0.5, 0.25]);       // header.w：原填充位 → specularScale
    // UBO 是 f32：颜色分量与 fround(f64) 逐位相等
    expect(Array.from(ubo.subarray(4, 7))).toEqual([0.3, 0.6, 0.9].map(Math.fround));
    expect(Array.from(ubo.subarray(8, 11))).toEqual([0.2, 0.1, 0.05].map(Math.fround));

    const b0 = LOCAL_LIGHT_HEADER_FLOATS;
    expect(Array.from(ubo.subarray(b0, b0 + 4))).toEqual([1, 2, 3, 10]);      // slot0 = pos + range
    expect(Array.from(ubo.subarray(b0 + 4, b0 + 8))).toEqual([1, 0.5, 0.25, 2]); // slot1 = color + intensity
    expect(ubo[b0 + 11]).toBe(LocalLightKind.Point);
    expect(ubo[b0 + 12]).toBe(1.5);                                           // Point：s3.x = decay

    const b1 = b0 + FLOATS_PER_LOCAL_LIGHT;
    expect(ubo[b1 + 11]).toBe(LocalLightKind.Spot);
    expect(ubo[b1 + 12]).toBe(2);
    expect(ubo[b1 + 13]).toBe(Math.fround(Math.cos(0.2)));                      // cosInner
    expect(ubo[b1 + 14]).toBe(Math.fround(Math.cos(0.5)));                      // cosOuter

    const b2 = b0 + 2 * FLOATS_PER_LOCAL_LIGHT;
    expect(ubo[b2 + 11]).toBe(LocalLightKind.RectArea);
    expect(ubo[b2 + 12]).toBe(2);                                             // width
    expect(ubo[b2 + 13]).toBe(1);                                             // height
    expect(Math.hypot(ubo[b2 + 14], ubo[b2 + 15])).toBeCloseTo(1, 12);        // s3.zw = (cosφ, sinφ) 在单位圆上
  });

  it('矩形面光源：任意法线（含东西向墙 dir.z ≈ 0）下，GPU 按 (cosφ, sinφ) 还原的 right 与 light.right 一致', () => {
    const normals = [
      new Cartesian3(0, 0, -1),                                   // 正下（与地轴平行：走 (1,0,0) 参考轴）
      new Cartesian3(0, 0, 1),                                    // 正上
      new Cartesian3(-0.47, 0.88, 0),                             // 朝东的墙（dir.z = 0：旧的 right.xy 编码在此丢分量）
      new Cartesian3(0.86, -0.51, 0.0),                           // 朝西北
      new Cartesian3(0.55, 0.74, -0.38),                          // 一般斜向
      new Cartesian3(0.1, 0.2, 0.97),
    ];
    for (const dir of normals) {
      const light = new RectAreaLight({
        position: new Cartesian3(0.5, 0.5, 0.7),
        direction: dir,
        right: new Cartesian3(0.3, 0.4, 0.87),                   // 故意给一个不与法线正交的 right
        width: 2, height: 1, range: 30, intensity: 1,
      });
      // 构造后 right ⟂ 法线且为单位向量
      expect(Math.abs(Cartesian3.dot(light.right, light.direction))).toBeLessThan(1e-12);
      expect(Cartesian3.magnitude(light.right)).toBeCloseTo(1, 12);
      // 参考基正交归一
      const { right0, up0 } = rectAreaLightBasis(light.direction);
      expect(Cartesian3.magnitude(right0)).toBeCloseTo(1, 12);
      expect(Math.abs(Cartesian3.dot(right0, light.direction))).toBeLessThan(1e-12);
      expect(Math.abs(Cartesian3.dot(up0, light.direction))).toBeLessThan(1e-12);
      expect(Math.abs(Cartesian3.dot(up0, right0))).toBeLessThan(1e-12);
      expect(Cartesian3.magnitude(up0)).toBeCloseTo(1, 12);

      const mgr = new LocalLightManager();
      mgr.add(light);
      const ubo = mgr.packUniformBuffer();
      const b = LOCAL_LIGHT_HEADER_FLOATS;
      const cosPhi = ubo[b + 14], sinPhi = ubo[b + 15];
      // GPU 还原（localLightRectRight 同式）：right = r0·cosφ + u0·sinφ。
      // UBO 是 f32 → cosφ / sinφ 带 ~1e-8 量化，还原精度取 1e-6（f32 量级）。
      expect(right0.x * cosPhi + up0.x * sinPhi).toBeCloseTo(light.right.x, 6);
      expect(right0.y * cosPhi + up0.y * sinPhi).toBeCloseTo(light.right.y, 6);
      expect(right0.z * cosPhi + up0.z * sinPhi).toBeCloseTo(light.right.z, 6);
    }
    // right 与法线平行 → 退回参考右方向，而不是零向量
    const parallel = new RectAreaLight({
      position: new Cartesian3(0, 0, 0.9), direction: new Cartesian3(0, 0, -1), right: new Cartesian3(0, 0, 1), width: 1, height: 1,
    });
    expect(Cartesian3.magnitude(parallel.right)).toBeCloseTo(1, 12);
    expect(Math.abs(Cartesian3.dot(parallel.right, parallel.direction))).toBeLessThan(1e-12);
  });

  it('computeDistanceAttenuation：归一化 range（10 m / 100 m / 2 km）下 d=0 为 1、单调递减、d ≥ range 严格 0', () => {
    for (const rangeM of [10, 100, 2000]) {
      const range = rangeM / ES;
      expect(computeDistanceAttenuation(0, range, 2)).toBeCloseTo(1, 9);
      let prev = Number.POSITIVE_INFINITY;
      for (let f = 0.05; f < 1; f += 0.05) {
        const a = computeDistanceAttenuation(range * f, range, 2);
        expect(a).toBeGreaterThan(0);
        expect(a).toBeLessThan(prev);
        prev = a;
      }
      expect(computeDistanceAttenuation(range, range, 2)).toBe(0);
      expect(computeDistanceAttenuation(range * 2, range, 2)).toBe(0);
      expect(computeDistanceAttenuation(1, 0, 2)).toBe(0);
    }
  });

  it('上限保护不破坏：第 17 盏抛错；禁用 / 零强度的灯不进 UBO', () => {
    const mgr = new LocalLightManager();
    for (let i = 0; i < MAX_LOCAL_LIGHTS; i++) mgr.add(new PointLight({ position: new Cartesian3(i, 0, 0) }));
    expect(() => mgr.add(new PointLight({ position: new Cartesian3(99, 0, 0) }))).toThrow();
    mgr.list[0].enabled = false;
    mgr.list[1].intensity = 0;
    expect(mgr.packUniformBuffer()[0]).toBe(MAX_LOCAL_LIGHTS - 2);
  });
});

/**
 * 按 UBO 数据求值的 WGSL 镜像（evaluateLocalLightsWGSL 逐式对应）：用来验证
 * 「CPU 参考 = GPU 公式」——GPU 只看得到 UBO 里的数字（含矩形面光源的角编码）。
 */
function evalWGSLMirror(
  ubo: Float32Array,
  worldPos: Cartesian3,
  normal: Cartesian3,
  viewDir: Cartesian3,
  albedo: [number, number, number],
  hemiScale = 1,
  specularScale = 1,
): [number, number, number] {
  const n = Cartesian3.normalize(normal, new Cartesian3());
  const v = Cartesian3.normalize(viewDir, new Cartesian3());
  const out: [number, number, number] = [0, 0, 0];
  if (ubo[1] > 0.5) {
    const up = Cartesian3.normalize(worldPos, new Cartesian3());
    const w = 0.5 * Cartesian3.dot(n, up) + 0.5;
    for (let c = 0; c < 3; c++) {
      const ground = ubo[8 + c], sky = ubo[4 + c];
      out[c] += albedo[c] * (ground + (sky - ground) * w) * ubo[2] * hemiScale;
    }
  }
  const count = Math.min(16, Math.trunc(Math.max(0, ubo[0])));
  for (let i = 0; i < count; i++) {
    const b = 12 + i * 16;
    const pos = new Cartesian3(ubo[b], ubo[b + 1], ubo[b + 2]);
    const range = ubo[b + 3];
    const color: [number, number, number] = [ubo[b + 4], ubo[b + 5], ubo[b + 6]];
    const intensity = ubo[b + 7];
    const dir = Cartesian3.normalize(new Cartesian3(ubo[b + 8], ubo[b + 9], ubo[b + 10]), new Cartesian3());
    const kind = Math.round(ubo[b + 11]);
    let toLight = Cartesian3.subtract(pos, worldPos, new Cartesian3());
    if (kind === 2) {
      const { right0, up0 } = rectAreaLightBasis(dir);
      const right = new Cartesian3(
        right0.x * ubo[b + 14] + up0.x * ubo[b + 15],
        right0.y * ubo[b + 14] + up0.y * ubo[b + 15],
        right0.z * ubo[b + 14] + up0.z * ubo[b + 15]);
      const up = Cartesian3.cross(dir, right, new Cartesian3());
      const toP = Cartesian3.negate(toLight, new Cartesian3());
      const projR = Math.max(-ubo[b + 12] * 0.5, Math.min(ubo[b + 12] * 0.5, Cartesian3.dot(toP, right)));
      const projU = Math.max(-ubo[b + 13] * 0.5, Math.min(ubo[b + 13] * 0.5, Cartesian3.dot(toP, up)));
      toLight = new Cartesian3(
        right.x * projR + up.x * projU - toP.x,
        right.y * projR + up.y * projU - toP.y,
        right.z * projR + up.z * projU - toP.z);
    }
    const dist = Cartesian3.magnitude(toLight);
    if (dist >= range) continue;
    const L = dist > 1e-9 ? Cartesian3.multiplyByScalar(toLight, 1 / dist, new Cartesian3()) : n;
    const ndotl = Math.max(0, Cartesian3.dot(n, L));
    if (ndotl <= 0) continue;
    let atten = computeDistanceAttenuation(dist, range, kind === 0 ? ubo[b + 12] : 2);
    const cosA = Cartesian3.dot(Cartesian3.negate(L, new Cartesian3()), dir);
    if (kind === 1) {
      const t = Math.min(1, Math.max(0, (cosA - ubo[b + 14]) / (ubo[b + 13] - ubo[b + 14])));
      atten *= t * t * (3 - 2 * t);
    } else if (kind === 2) {
      atten *= Math.max(0, cosA);
    }
    if (atten <= 0) continue;
    const half = Cartesian3.add(L, v, new Cartesian3());
    const invHalf = 1 / Math.max(Cartesian3.magnitude(half), 1e-6);
    const ndoth = Math.max(0, Cartesian3.dot(n, Cartesian3.multiplyByScalar(half, invHalf, new Cartesian3())));
    const spec = 0.25 * Math.pow(ndoth, 32) * ubo[3] * specularScale;
    const weight = intensity * atten;
    for (let c = 0; c < 3; c++) out[c] += (albedo[c] * ndotl + spec) * color[c] * weight;
  }
  return out;
}

describe('CPU 参考 evaluateLocalLighting 与 GPU 公式（按 UBO 数据求值的镜像）同向', () => {
  const up = new Cartesian3(0, 0, 1);
  /** 街道场景：暖色点光（40 m 高）+ 冷色聚光（300 m 高朝下）+ 幕墙矩形面光 + 半球光。 */
  function makeScene(): LocalLightManager {
    const mgr = new LocalLightManager();
    mgr.hemisphere = new HemisphereLight({ skyColor: [0.4, 0.6, 1.0], groundColor: [0.2, 0.15, 0.1], intensity: 0.6 });
    mgr.add(new PointLight({ position: new Cartesian3(1, 0, 40 / ES), color: [1, 0.7, 0.3], intensity: 3, range: 400 / ES }));
    mgr.add(new SpotLight({ position: new Cartesian3(1, 0.0005, 300 / ES), direction: new Cartesian3(0, 0, -1), color: [0.3, 0.85, 1], intensity: 4, range: 800 / ES, innerConeRad: 0.2, outerConeRad: 0.5 }));
    mgr.add(new RectAreaLight({ position: new Cartesian3(1, 0.002, 60 / ES), direction: new Cartesian3(0, -1, 0), right: new Cartesian3(0, 0, 1), width: 120 / ES, height: 30 / ES, color: [1, 0.9, 0.8], intensity: 2, range: 300 / ES }));
    return mgr;
  }
  /** 40 个采样点：街道附近不同高度 × 各种朝向的墙面 / 地面。 */
  const samples: Array<[Cartesian3, Cartesian3]> = [];
  for (let i = 0; i < 40; i++) {
    const t = (i / 39) * 2 - 1;
    samples.push([
      new Cartesian3(1, t * 0.0004, (i % 5) * 30 / ES),
      new Cartesian3(i % 2, i % 3 === 0 ? 1 : 0, (i % 4) - 1.5),
    ]);
  }
  const albedo: [number, number, number] = [0.6, 0.65, 0.7];

  it('点光 + 聚光 + 矩形面光 + 半球光：40 个采样点 CPU 与镜像逐通道一致（相对误差 < 1e-6）', () => {
    const mgr = makeScene();
    const ubo = mgr.packUniformBuffer();
    expect(ubo[0]).toBe(3);
    let lit = 0;
    samples.forEach(([p, n], idx) => {
      const v = Cartesian3.normalize(Cartesian3.subtract(new Cartesian3(1, -0.0006, 900 / ES), p, new Cartesian3()), new Cartesian3());
      const cpu = evaluateLocalLighting(p, n, v, albedo, mgr.list, mgr.hemisphere);
      const gpu = evalWGSLMirror(ubo, p, n, v, albedo);
      for (let c = 0; c < 3; c++) {
        if (cpu[c] > 1e-6) lit++;
        // UBO 是 f32：位置 / 半径 / 颜色带 ~6e-8 相对量化 → 同向判定取 1e-6
        expect(Math.abs(gpu[c] - cpu[c]) / Math.max(Math.abs(cpu[c]), 1e-6), `sample ${idx} ch${c}`).toBeLessThan(1e-6);
      }
    });
    expect(lit).toBeGreaterThan(0); // 场景确实在照亮采样点（不是全体 0 的平凡一致）
  });

  it('hemiScale（AO）只缩放半球光项、specularScale 只缩放高光项：CPU 与镜像同样响应', () => {
    const mgr = makeScene();
    const ubo = mgr.packUniformBuffer();
    const [p, n] = samples[7];
    const base = evaluateLocalLighting(p, n, up, albedo, mgr.list, mgr.hemisphere);
    const noHemi = evaluateLocalLighting(p, n, up, albedo, mgr.list, null);
    const hemiPart = base.map((x, c) => x - noHemi[c]) as [number, number, number];
    // hemiScale = 0.3：半球项 × 0.3，局部光项不变
    const scaledCpu = noHemi.map((x, c) => x + hemiPart[c] * 0.3) as [number, number, number];
    const scaledGpu = evalWGSLMirror(ubo, p, n, up, albedo, 0.3, 1);
    scaledGpu.forEach((x, c) => expect(x / scaledCpu[c]).toBeCloseTo(1, 6));
    expect(hemiPart.some((x) => x > 0)).toBe(true);
    // specularScale = 0：高光归零（只减不增）
    const noSpec = evaluateLocalLighting(p, n, up, albedo, mgr.list, mgr.hemisphere, undefined, 0);
    const noSpecGpu = evalWGSLMirror(ubo, p, n, up, albedo, 1, 0);
    noSpecGpu.forEach((x, c) => expect(x / noSpec[c]).toBeCloseTo(1, 6));
    noSpec.forEach((x, c) => expect(x).toBeLessThanOrEqual(base[c] + 1e-15));
  });

  it('半球光朝天取天空色、朝地取地面色（WGSL 以地心方向为天顶）', () => {
    const hemi = new HemisphereLight({ skyColor: [0.2, 0.4, 1.0], groundColor: [0.8, 0.2, 0.1], intensity: 1.0 });
    const p = new Cartesian3(0, 0, 1);
    const top = evaluateLocalLighting(p, up, up, [1, 1, 1], [], hemi);
    const bottom = evaluateLocalLighting(p, new Cartesian3(0, 0, -1), up, [1, 1, 1], [], hemi);
    expect(top[2]).toBeCloseTo(1.0, 6);
    expect(top[0]).toBeCloseTo(0.2, 6);
    expect(bottom[0]).toBeCloseTo(0.8, 6);
    // 镜像同向（不传 upDir：地心方向 = +z；UBO f32 → 6 位）
    const mgr = new LocalLightManager();
    mgr.hemisphere = hemi;
    const ubo = mgr.packUniformBuffer();
    evalWGSLMirror(ubo, p, up, up, [1, 1, 1]).forEach((x, c) => expect(x / top[c]).toBeCloseTo(1, 6));
    evalWGSLMirror(ubo, p, new Cartesian3(0, 0, -1), up, [1, 1, 1]).forEach((x, c) => expect(x / bottom[c]).toBeCloseTo(1, 6));
  });

  it('聚光：锥内受照、过渡带居中、锥外严格 0（内外锥 smoothstep）；点光：range 外严格 0', () => {
    // 聚光在 100 m 高朝下，内锥 0.1 rad（5.7°）、外锥 0.25 rad（14.3°）
    const spot = new SpotLight({
      position: new Cartesian3(0, 0, 100 / ES), direction: new Cartesian3(0, 0, -1), color: [1, 1, 1],
      intensity: 2, range: 500 / ES, innerConeRad: 0.1, outerConeRad: 0.25,
    });
    const nUp = new Cartesian3(0, 0, 1);
    const ground = (xM: number) => new Cartesian3(xM / ES, 0, 0);
    const litAt = (xM: number) => evaluateLocalLighting(ground(xM), nUp, nUp, [1, 1, 1], [spot])[2];
    const centre = litAt(0);
    const inner = litAt(5);       // 半角 ≈ 2.9° < 内锥：全亮
    const midCone = litAt(20);    // 半角 ≈ 11.3°：内外锥之间（过渡带）
    const outside = litAt(30);    // 半角 ≈ 16.7° > 外锥 14.3°
    expect(centre).toBeGreaterThan(0);
    expect(inner).toBeGreaterThan(0);
    expect(midCone).toBeGreaterThan(0);
    expect(midCone).toBeLessThan(inner);
    expect(outside).toBe(0);
    const point = new PointLight({ position: new Cartesian3(0, 0, 10 / ES), range: 50 / ES, intensity: 1 });
    expect(evaluateLocalLighting(ground(10), nUp, nUp, [1, 1, 1], [point])[0]).toBeGreaterThan(0);
    expect(evaluateLocalLighting(ground(100), nUp, nUp, [1, 1, 1], [point])[0]).toBe(0);
  });
});

// ── 6. Scene 接线（默认值 + 惰性）────────────────────────────────────────────

describe('Scene 接线：默认关闭零回归 + 惰性', () => {
  it('localLightingEnabled / ssao.enabled 默认 false；localLights 惰性且稳定；ssao 默认参数；未初始化 render 早退', () => {
    const h = makeHarness();
    const scene = new Scene(h.ctx);
    expect(scene.localLightingEnabled).toBe(false);
    expect(scene.ssao.enabled).toBe(false);
    expect(scene.ssao.radius).toBe(SSAO_DEFAULTS.radiusM);
    expect(scene.ssao.intensity).toBe(SSAO_DEFAULTS.intensity);
    expect(scene.ssao.bias).toBe(SSAO_DEFAULTS.biasM);
    expect(scene.ssao.preview).toBe(SSAO_DEFAULTS.preview);
    // 默认关闭：从未创建任何 GPU buffer / pass
    expect(h.buffers).toHaveLength(0);
    const lm1 = scene.localLights;
    expect(lm1).toBeInstanceOf(LocalLightManager);
    expect(scene.localLights).toBe(lm1);
    expect(lm1.list).toHaveLength(0);
    expect(h.buffers).toHaveLength(0); // 访问管理器仍不碰 GPU
    // 未初始化的 render() 直接早退，不分配
    expect(() => scene.render()).not.toThrow();
    expect(h.buffers).toHaveLength(0);
  });
});
