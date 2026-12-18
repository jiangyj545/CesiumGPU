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
  LIGHTING_GROUP3_BINDINGS,
  PBR_PARAMS_UBO_BYTES,
  injectPbrCore,
  injectShadowCore,
  injectCloudShadowCore,
  injectAPCore,
  selectLightingShader,
} from '../../src/shaders/LightingShader';
import { LightingPass } from '../../src/scene/passes/LightingPass';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Context } from '../../src/renderer/Context';
import {
  LAYOUT_RULES,
  blankWgslComments,
  collectWgslDefs,
  layoutStruct,
  structDef,
} from '../shaders/wgslUniformLayout';

/**
 * PBR 光照变体 + LightingPass 接线（材质与色彩改造 W1 · T5，记录型桩 device，无 WebGPU）：
 *  1. selectLightingShader 第 6 参：pbr=false / linear=false 返回原串（同一引用）；pbr 变体含
 *     组 1 binding 5/6、组 3 binding 11、GGX D/G/F、EnvBRDFApprox、`legacyDirectionalLight`
 *     （旧函数体逐字保留）与同签名分派器；16 组合两两不同、惰性缓存；
 *  2. hasSky（已含 AP）→ IBL 走 atmAerialColor 6 方向；否则半球环境光；SSAO 先注入时 IBL 乘 AO；
 *  3. 锚点漂移 / 重复注入抛错；与 CSSM / 云影 / AP 链式组合合法；全部变体过 WGSL 静态守卫且花括号配平；
 *  4. PbrParams 16 B 布局对账；binding 分配表 pbrParamsUbo = 11；
 *  5. LightingPass：BGL1 恒含 binding 5/6、BG1 绑 material / emissive 视图；setPbrActive 切换重建
 *     （无阴影补占位组 2 + 组 3 binding 11）；setPbrIblScale 只写 UBO；resize 换新视图。
 */

const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;

// ── WGSL 静态守卫（tests/shaders/wgslLetReassign.spec.ts 同款规则的精简副本）────────

function stripWgslComments(wgsl: string): string {
  return wgsl
    .split('\n')
    .map((l) => l.replace(/\/\/.*$/, ''))
    .join('\n')
    .replace(/\/\*[\s\S]*?\*\//g, '');
}

const WGSL_BUILTINS = new Set([
  'vec2', 'vec3', 'vec4', 'vec2f', 'vec3f', 'vec2u', 'vec3u', 'vec2i', 'vec3i', 'vec4f',
  'mat2x2', 'mat3x3', 'mat4x4', 'mat3x3f', 'f32', 'u32', 'i32', 'bool', 'array',
  'dot', 'cross', 'distance', 'length', 'normalize', 'reflect', 'refract', 'faceForward',
  'abs', 'sign', 'clamp', 'saturate', 'min', 'max', 'mix', 'step', 'smoothstep', 'fma',
  'floor', 'ceil', 'round', 'trunc', 'fract', 'modf', 'lerp', 'pow', 'exp', 'exp2', 'log', 'log2',
  'sqrt', 'inverseSqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2', 'sinh', 'cosh', 'tanh',
  'select', 'unpack4x8snorm',
  'textureSample', 'textureSampleLevel', 'textureSampleCompare', 'textureSampleCompareLevel',
  'textureLoad', 'textureStore', 'textureDimensions', 'textureNumLevels', 'textureGather',
  'dpdx', 'dpdy', 'fwidth', 'dpdxCoarse', 'dpdyCoarse',
  'bitcast', 'countOneBits', 'reverseBits', 'all', 'any', 'transpose', 'determinant',
]);

const KEYWORDS_NOT_CALLS = new Set([
  'if', 'for', 'while', 'switch', 'return', 'discard', 'let', 'var', 'const', 'fn', 'struct', 'loop', 'break', 'continue', 'else',
]);

function scanUnresolvedCalls(wgsl: string): string[] {
  const cleaned = stripWgslComments(wgsl);
  const defined = new Set<string>();
  for (const m of cleaned.matchAll(/\bfn\s+([a-zA-Z_]\w*)\s*[<(]/g)) defined.add(m[1]);
  const called = new Set<string>();
  for (const m of cleaned.matchAll(/(?<![.\w@$])([a-zA-Z_]\w*)\s*\(/g)) {
    if (!KEYWORDS_NOT_CALLS.has(m[1])) called.add(m[1]);
  }
  return [...called].filter((n) => !defined.has(n) && !WGSL_BUILTINS.has(n));
}

function scanUnresolvedConsts(wgsl: string): string[] {
  const cleaned = stripWgslComments(wgsl);
  const defined = new Set<string>();
  for (const m of cleaned.matchAll(/\bconst\s+([A-Za-z_]\w*)/g)) defined.add(m[1]);
  for (const m of cleaned.matchAll(/\b(?:let|var|fn|struct)\s+([A-Za-z_]\w*)/g)) defined.add(m[1]);
  return [...new Set([...cleaned.matchAll(/\b([A-Z][A-Z0-9_]{1,})\b/g)].map((m) => m[1]))]
    .filter((n) => !defined.has(n));
}

function scanDuplicateDefs(wgsl: string): string[] {
  const cleaned = stripWgslComments(wgsl);
  const counts = new Map<string, number>();
  for (const m of cleaned.matchAll(/\bfn\s+([A-Za-z_]\w*)\s*[(<]/g)) counts.set(m[1], (counts.get(m[1]) ?? 0) + 1);
  for (const m of cleaned.matchAll(/(?:^|\n)\s*const\s+([A-Za-z_]\w*)\s*:/g)) counts.set(m[1], (counts.get(m[1]) ?? 0) + 1);
  return [...counts.entries()].filter(([, n]) => n > 1).map(([name]) => name);
}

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
        if (re.test(lines[j])) { hits.push(decl[1]); break; }
      }
    });
  }
  return hits;
}

const WGSL_RESERVED = new Set([
  'NULL', 'Self', 'abstract', 'active', 'alignas', 'alignof', 'as', 'asm', 'async', 'attribute', 'auto',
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
    if (WGSL_RESERVED.has(m[1])) hits.push(m[1]);
  }
  return hits;
}

function braceBalanced(wgsl: string): boolean {
  let depth = 0;
  for (const ch of stripWgslComments(wgsl)) {
    if (ch === '{') depth++;
    else if (ch === '}') { depth--; if (depth < 0) return false; }
  }
  return depth === 0;
}

function wgslGuard(wgsl: string): string[] {
  return [
    ...scanUnresolvedCalls(wgsl), ...scanUnresolvedConsts(wgsl), ...scanDuplicateDefs(wgsl),
    ...scanLetReassign(wgsl), ...scanReservedDecls(wgsl),
  ];
}

const count = (s: string, needle: string): number => s.split(needle).length - 1;

// ── 变体工具 ─────────────────────────────────────────────────────────────────

const TAIL_LDR_TEXT = `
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
const TAIL_HDR_TEXT = `
  // P2 HDR passthrough: tone mapping + gamma move to ToneMappingPass
  return vec4<f32>(color, 1.0);
}
`;
/** HDR 直通 + PBR 尾段（LightingShader.TAIL_PASSTHROUGH_PBR 的逐字节副本）。 */
const TAIL_PASSTHROUGH_PBR_TEXT = `
  // toneMapping:'none' 调试直通 + PBR：PBR 像素（shadingModel 1）在线性域 → 输出前 gamma 2.2
  // 编码到显示域（不做色调映射）；legacy / 地表 / unlit 像素已是显示域，原样直通。
  if (gShadingModel >= PBR_SHADING_MODEL_ID) {
    color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  }

  return vec4<f32>(color, 1.0);
}
`;
/** 线性 HDR + PBR 尾段（LightingShader.TAIL_LINEAR_PBR 的逐字节副本）。 */
const TAIL_LINEAR_PBR_TEXT = `
  // W1 线性 HDR：显示域 → 线性（gamma 2.2 解码）；PBR 像素（shadingModel 1）已在线性域，原样输出。
  // 色调映射 + gamma 编码只在 ToneMappingPass 做一次。
  if (gShadingModel < 0.5) {
    color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2));
  }

  return vec4<f32>(color, 1.0);
}
`;

/** 期望映射：4 开关 → 既有 16 个导出常量。 */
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

const BOOLS = [false, true];
const COMBOS: Array<[boolean, boolean, boolean, boolean]> = [];
for (const hdr of BOOLS) for (const shadow of BOOLS) for (const cloud of BOOLS) for (const aerial of BOOLS) {
  COMBOS.push([hdr, shadow, cloud, aerial]);
}

/** 完整函数文本（从 `fn name(` 到行首 `}` 的下一行）。 */
function fnText(src: string, name: string): string {
  const start = src.indexOf(`fn ${name}(`);
  if (start < 0) throw new Error(`fn ${name} not found`);
  const end = src.indexOf('\n}\n', start);
  return src.slice(start, end + 3);
}

// ── 记录型桩（LightingPass 接线）────────────────────────────────────────────

interface BglRec { label: string | undefined; entries: GPUBindGroupLayoutEntry[] }
interface LayoutRec { label: string | undefined; bindGroupLayouts: BglRec[] }
interface BgRec { label: string | undefined; layout: unknown; entries: GPUBindGroupEntry[] }
interface WriteRec { label: string; f32: Float32Array }

function makeHarness() {
  const h = {
    ctx: null as unknown as Context,
    writes: [] as WriteRec[],
    buffers: [] as { label: string; size: number; destroy: ReturnType<typeof vi.fn> }[],
    modules: [] as { code: string; label: string | undefined }[],
    pipelines: [] as { label: string | undefined }[],
    layouts: [] as LayoutRec[],
    bgls: [] as BglRec[],
    bindGroups: [] as BgRec[],
  };
  const recordWrite = (buffer: { label?: string }, data: BufferSource): void => {
    h.writes.push({ label: buffer?.label ?? '', f32: new Float32Array(data as Float32Array) });
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => {
      const b = { label: d.label ?? '', size: d.size, destroy: vi.fn() };
      h.buffers.push(b);
      return { label: d.label, size: d.size, destroy: b.destroy };
    },
    createTexture: () => ({ createView: () => ({}), destroy: vi.fn() }),
    createSampler: () => ({}),
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor): BglRec => {
      const rec: BglRec = { label: d.label, entries: d.entries };
      h.bgls.push(rec);
      return rec as unknown as GPUBindGroupLayout;
    },
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor): GPUPipelineLayout => {
      const rec: LayoutRec = { label: d.label, bindGroupLayouts: d.bindGroupLayouts as BglRec[] };
      h.layouts.push(rec);
      return {
        label: d.label,
        bindGroupLayouts: rec.bindGroupLayouts,
        getBindGroupLayout: (i: number) => rec.bindGroupLayouts[i],
      } as unknown as GPUPipelineLayout;
    },
    createShaderModule: (d: GPUShaderModuleDescriptor) => {
      h.modules.push({ code: d.code as string, label: d.label });
      return { code: d.code as string, label: d.label };
    },
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      h.pipelines.push({ label: d.label });
      const layouts = ((d.layout as unknown as LayoutRec).bindGroupLayouts) as BglRec[];
      return { label: d.label, getBindGroupLayout: (i: number) => layouts[i] } as unknown as GPURenderPipeline;
    },
    createBindGroup: (d: GPUBindGroupDescriptor) => {
      const rec: BgRec = { label: d.label, layout: d.layout, entries: d.entries };
      h.bindGroups.push(rec);
      return rec as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer: vi.fn((buffer: { label?: string }, _offset: number, data: BufferSource) => recordWrite(buffer, data)),
      writeTexture: vi.fn(),
    },
  };
  const ctx = {
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 64,
    drawingBufferHeight: 64,
    writeBuffer: vi.fn((buffer: { label?: string }, _offset: number, data: BufferSource) => recordWrite(buffer, data)),
    createSampler: () => ({}),
  } as unknown as Context;
  h.ctx = ctx;
  return h;
}

function makeEncoder(): { encoder: GPUCommandEncoder; renderPasses: Record<string, ReturnType<typeof vi.fn>>[] } {
  const renderPasses: Record<string, ReturnType<typeof vi.fn>>[] = [];
  const encoder = {
    beginRenderPass: vi.fn((_desc: GPURenderPassDescriptor) => {
      const p = { setPipeline: vi.fn(), setBindGroup: vi.fn(), draw: vi.fn(), end: vi.fn() };
      renderPasses.push(p);
      return p;
    }),
  } as unknown as GPUCommandEncoder;
  return { encoder, renderPasses };
}

let gbSeq = 0;
function makeGBufferFake(): GBufferPass {
  gbSeq += 1;
  const id = gbSeq;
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

const SHADOW_SRC = {
  ubo: { label: 'shadowUbo' },
  textureView: { label: 'shadowTex' },
  comparisonSampler: { label: 'shadowCmp' },
} as never;

const AERIAL_SRC = {
  view: { label: 'skyView' },
  atmosphereParamsBuffer: { label: 'atmosphereParamsBuffer' },
  sunDir: [0, 0, 1],
} as never;

const lastLayout = (h: ReturnType<typeof makeHarness>): LayoutRec => h.layouts[h.layouts.length - 1];
const lastModule = (h: ReturnType<typeof makeHarness>): string => h.modules[h.modules.length - 1].code;
const lastBg = (h: ReturnType<typeof makeHarness>, label: string): BgRec => {
  const list = h.bindGroups.filter((b) => b.label === label);
  return list[list.length - 1];
};
const bindingsOf = (rec: { entries: { binding: number }[] }): number[] => rec.entries.map((e) => e.binding);
const pbrWrites = (h: ReturnType<typeof makeHarness>) => h.writes.filter((w) => w.label === 'LightingPass.PbrParamsUBO');

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { TEXTURE_BINDING: 0x100, STORAGE_BINDING: 0x80, COPY_DST: 0x08, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: STAGE_VERTEX, FRAGMENT: STAGE_FRAGMENT, COMPUTE: 4 };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40, COPY_DST: 0x08 };
});

// ── 1. selectLightingShader 第 6 参：零回归 + pbr 变体 ───────────────────────

describe('selectLightingShader：第 6 参 pbr / linear', () => {
  it('pbr=false / linear=false / {} 都回到原变体（同一引用）；true 等价 {pbr:true}；LDR 下 linear 被忽略', () => {
    for (const [hdr, shadow, cloud, aerial] of COMBOS) {
      const base = EXPECT_BASE(hdr, shadow, cloud, aerial);
      expect(selectLightingShader(hdr, shadow, cloud, aerial, false, { linear: false, pbr: false })).toBe(base);
      expect(selectLightingShader(hdr, shadow, cloud, aerial, false, {})).toBe(base);
      expect(selectLightingShader(hdr, shadow, cloud, aerial, false, true))
        .toBe(selectLightingShader(hdr, shadow, cloud, aerial, false, { pbr: true }));
      expect(selectLightingShader(hdr, shadow, cloud, aerial, false, true)).not.toBe(base);
    }
    expect(selectLightingShader(false, false, false, false, false, { linear: true })).toBe(LIGHTING_SHADER);
    expect(selectLightingShader(true, false, false, false, false, { linear: true })).not.toBe(LIGHTING_SHADER_HDR);
  });

  it('pbr 变体（16 组合）：binding 5/6/11、GGX、EnvBRDFApprox、legacyDirectionalLight 恰一次且函数体逐字保留、分派器同签名', () => {
    for (const [hdr, shadow, cloud, aerial] of COMBOS) {
      const src = selectLightingShader(hdr, shadow, cloud, aerial, false, { pbr: true });
      const label = `(${hdr},${shadow},${cloud},${aerial})`;
      expect(src, label).toContain('@group(1) @binding(5) var gMaterial : texture_2d<f32>;');
      expect(src).toContain('@group(1) @binding(6) var gEmissive : texture_2d<f32>;');
      expect(src).toContain(`@group(3) @binding(${LIGHTING_GROUP3_BINDINGS.pbrParamsUbo}) var<uniform> pbrParams : PbrParams;`);
      expect(count(src, 'fn computeDirectionalLight(')).toBe(1);
      expect(count(src, 'fn legacyDirectionalLight(')).toBe(1);
      expect(src).toContain('if (gShadingModel >= PBR_SHADING_MODEL_ID) {\n    return pbrDirectLight(light, normal, viewDir, albedo);\n  }\n  return legacyDirectionalLight(light, normal, viewDir, albedo);');
      expect(src).toContain('fn pbrDirectLight(');
      expect(src).toContain('fn pbrDggx(');
      expect(src).toContain('fn pbrGsmith(');
      expect(src).toContain('fn pbrFschlick(');
      expect(src).toContain('fn pbrEnvBrdfApprox(');
      expect(src).toContain('  var albedo   = albedo4.rgb;');
      // 旧函数体逐字保留：legacyDirectionalLight 文本 = 基础变体 computeDirectionalLight 的文本（仅改名）
      const legacyInPbr = fnText(src, 'legacyDirectionalLight');
      const legacyInBase = fnText(EXPECT_BASE(hdr, shadow, cloud, aerial), 'computeDirectionalLight');
      expect(legacyInPbr.replace('fn legacyDirectionalLight(', 'fn computeDirectionalLight(')).toBe(legacyInBase);
      expect(legacyInPbr).toContain('let specular = pow(NdotH, 32.0) * 0.3 * gGlobeSpecScale;');
      // 材质读取在镜面开关块之后、光照累加器之前；间接光在地表下限块之前
      const specIdx = src.indexOf('    gGlobeSpecScale = 0.0;\n  }');
      const loadIdx = src.indexOf('let material4 = textureLoad(gMaterial, gbufPx, 0);');
      const colorIdx = src.indexOf('  var color = vec3<f32>(0.0);');
      const indirectIdx = src.indexOf('color += pbrIndirect(normal, viewDir, normalize(worldPos), albedo);');
      const floorIdx = src.indexOf('  if (isGlobe) {\n    color = max(color, albedo * vec3<f32>(0.3));');
      for (const i of [specIdx, loadIdx, colorIdx, indirectIdx, floorIdx]) expect(i, label).toBeGreaterThan(0);
      expect(specIdx).toBeLessThan(loadIdx);
      expect(loadIdx).toBeLessThan(colorIdx);
      expect(indirectIdx).toBeGreaterThan(colorIdx);
      expect(indirectIdx).toBeLessThan(floorIdx);
      // 四个 LOOP_* 循环锚点不变（仍按同名调用分派器）
      expect(src).toContain('computeDirectionalLight(lighting.lights[i], normal, viewDir, albedo)');
      // 尾段：LDR 沿用 Reinhard + gamma（PBR 像素照常）；HDR 直通（toneMapping:'none'）对 PBR 像素 gamma 编码
      if (!hdr) expect(src.endsWith(TAIL_LDR_TEXT), label).toBe(true);
      else expect(src.endsWith(TAIL_PASSTHROUGH_PBR_TEXT), label).toBe(true);
    }
  });

  it('HDR 直通 + pbr（toneMapping:none 调试模式）：只对 PBR 像素 gamma 2.2 编码、无 Reinhard / 无线性解码；linear+pbr 仍是线性尾段；无 pbr 的 HDR 直通原文不变', () => {
    for (const shadow of BOOLS) for (const aerial of BOOLS) {
      const src = selectLightingShader(true, shadow, false, aerial, false, { pbr: true });
      expect(src.endsWith(TAIL_PASSTHROUGH_PBR_TEXT)).toBe(true);
      expect(src).not.toContain('color = color / (color + vec3<f32>(1.0));');
      expect(src).not.toContain('pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2))');
      expect(selectLightingShader(true, shadow, false, aerial, false, { linear: true, pbr: true }).endsWith(TAIL_LINEAR_PBR_TEXT)).toBe(true);
      expect(selectLightingShader(true, shadow, false, aerial).endsWith(TAIL_HDR_TEXT)).toBe(true);
    }
  });

  it('hasSky（已含 AP）→ IBL 走 atmAerialColor 6 方向 + 反射；否则半球环境光', () => {
    for (const hdr of BOOLS) for (const shadow of BOOLS) for (const cloud of BOOLS) {
      const sky = selectLightingShader(hdr, shadow, cloud, true, false, { pbr: true });
      const noSky = selectLightingShader(hdr, shadow, cloud, false, false, { pbr: true });
      expect(sky).toContain('atmAerialColor(dirs[i], up, sunDir);');
      expect(sky).toContain('atmAerialColor(reflDir, up, sunDir);');
      expect(noSky).not.toContain('atmAerialColor(');
      expect(noSky).toContain('lighting.lights[0].color.rgb * lighting.lights[0].ambientIntensity');
      expect(noSky).toContain('let hemiT = clamp(dot(normal, up) * 0.5 + 0.5, 0.0, 1.0);');
    }
  });

  it('SSAO 先注入时 IBL 乘 gAmbientOcclusion（AO 只乘间接光）；无 SSAO 不乘', () => {
    const withSsao = selectLightingShader(false, false, false, false, { ssao: true }, { pbr: true });
    expect(withSsao).toContain('let ao = gAo * gAmbientOcclusion * pbrParams.iblScale.x;');
    expect(withSsao).toContain('return albedo * hemi * ((1.0 - metallic) * ao) + gEmissiveColor;');
    expect(selectLightingShader(false, false, false, false, false, { pbr: true })).not.toContain('gAmbientOcclusion');
    // SSAO + hasSky（AP）：天空 IBL 版本同样乘 gAmbientOcclusion
    const skySsao = selectLightingShader(false, false, false, true, { localLights: true, ssao: true }, { pbr: true });
    expect(skySsao).toContain('let ao = gAo * gAmbientOcclusion * pbrParams.iblScale.x;');
    expect(skySsao).toContain('let diffuse = kd * albedo * avgSky;');
  });

  it('pbr 变体两两不同、不等于任一原变体；惰性缓存同引用', () => {
    const all: string[] = [];
    for (const [hdr, shadow, cloud, aerial] of COMBOS) {
      all.push(selectLightingShader(hdr, shadow, cloud, aerial, false, { pbr: true }));
    }
    expect(new Set(all).size).toBe(16);
    for (const [hdr, shadow, cloud, aerial] of COMBOS) {
      expect(all).not.toContain(EXPECT_BASE(hdr, shadow, cloud, aerial));
    }
    expect(selectLightingShader(true, true, false, true, false, { pbr: true }))
      .toBe(selectLightingShader(true, true, false, true, false, { pbr: true }));
  });
});

// ── 2. injectPbrCore：锚点、链式组合、守卫 ─────────────────────────────────────

describe('injectPbrCore：锚点与链式组合', () => {
  it('锚点漂移 / 重复注入抛错（禁止静默产出错误 shader）', () => {
    const base = LIGHTING_SHADER.slice(0, LIGHTING_SHADER.length - TAIL_LDR_TEXT.length);
    expect(() => injectPbrCore('fn fs_main() {}')).toThrow(/anchors drifted/);
    expect(() => injectPbrCore(base.replace('  let albedo   = albedo4.rgb;', '  let albedo = albedo4.rgb;'))).toThrow(/anchors drifted/);
    expect(() => injectPbrCore(base.replace('    gGlobeSpecScale = 0.0;', '    gGlobeSpecScale = 0.1;'))).toThrow(/anchors drifted/);
    expect(() => injectPbrCore(base.replace('fn computeDirectionalLight(', 'fn dirLight('))).toThrow(/anchors drifted/);
    expect(() => injectPbrCore(injectPbrCore(base))).toThrow(/already injected/);
  });

  it('与 CSSM / 云影 / AP 任意合法先后链式组合（pbr 最后）：全部锚点命中、过守卫、花括号配平', () => {
    const base = LIGHTING_SHADER.slice(0, LIGHTING_SHADER.length - TAIL_LDR_TEXT.length);
    const injectors = [injectShadowCore, injectCloudShadowCore, injectAPCore];
    const perms: number[][] = [];
    const permute = (arr: number[], cur: number[]) => {
      if (arr.length === 0) { perms.push(cur); return; }
      arr.forEach((x, i) => permute([...arr.slice(0, i), ...arr.slice(i + 1)], [...cur, x]));
    };
    permute([0, 1, 2], []);
    const bad: string[] = [];
    let legal = 0;
    for (const order of perms) {
      if (order.indexOf(0) > order.indexOf(1)) continue; // CSSM 不能链在云影之后（既有约束）
      legal++;
      const hasSky = true; // AP 始终在组合里
      let out = base;
      for (const idx of order) out = injectors[idx](out);
      out = injectPbrCore(out, { hasSky });
      bad.push(...wgslGuard(out));
      if (!braceBalanced(out + TAIL_LDR_TEXT)) bad.push('花括号不配平');
      if (count(out, 'fn legacyDirectionalLight(') !== 1) bad.push('legacyDirectionalLight ≠ 1');
      if (count(out, 'fn computeDirectionalLight(') !== 1) bad.push('computeDirectionalLight ≠ 1');
      if (count(out, '@fragment') !== 1) bad.push('@fragment ≠ 1');
      if (!out.includes('cssmShadowFactor(in.pos.xy, relEye, normal, viewDist)')) bad.push('缺 CSSM 循环');
      if (!out.includes('cloudShadowFactor(worldPos)')) bad.push('缺云影');
      if (!out.includes('if (aerialParams.strength > 0.0) {')) bad.push('缺 AP 雾');
      if (!out.includes('atmAerialColor(dirs[i], up, sunDir);')) bad.push('缺天空 IBL');
    }
    expect(legal).toBe(3);
    expect(bad).toEqual([]);
  });

  it('全部 pbr / linear 变体（16 × 局部光 / SSAO × linear × pbr）过 WGSL 静态守卫且花括号配平、@group ≤ 3', () => {
    const bad: string[] = [];
    let n = 0;
    for (const [hdr, shadow, cloud, aerial] of COMBOS) {
      for (const adv of [false, true, { ssao: true } as const, { localLights: true, ssao: true } as const]) {
        for (const out of [{ pbr: true }, { linear: true }, { linear: true, pbr: true }] as const) {
          const src = selectLightingShader(hdr, shadow, cloud, aerial, adv, out);
          bad.push(...wgslGuard(src));
          if (!braceBalanced(src)) bad.push(`v${n} 花括号不配平`);
          const maxG = Math.max(...[...src.matchAll(/@group\((\d+)\)/g)].map((m) => Number(m[1])));
          if (maxG > 3) bad.push(`v${n} @group(${maxG}) > 3`);
          n++;
        }
      }
    }
    expect(bad, bad.join('\n')).toEqual([]);
    expect(n).toBe(192);
  });

  it('PbrParams 16 B 布局（两种 vec2 对齐规则）；binding 分配表 pbrParamsUbo = 11 且互不重叠', () => {
    const defs = collectWgslDefs(blankWgslComments(selectLightingShader(false, false, false, false, false, { pbr: true })));
    const def = structDef(defs, 'PbrParams');
    expect(def.members.map((m) => m.name)).toEqual(['iblScale']);
    for (const rule of LAYOUT_RULES) {
      const layout = layoutStruct(def, defs, rule);
      expect(layout.offsets, rule).toEqual({ iblScale: 0 });
      expect(layout.size, rule).toBe(16);
    }
    expect(PBR_PARAMS_UBO_BYTES).toBe(16);
    const B = LIGHTING_GROUP3_BINDINGS;
    expect(B.pbrParamsUbo).toBe(11);
    const all = Object.values(B);
    expect(new Set(all).size).toBe(all.length);
  });
});

// ── 3. LightingPass 接线（mock device）────────────────────────────────────────

describe('LightingPass PBR 接线（mock device）', () => {
  it('默认关闭：BGL1 = [0..6]（5/6 = float 纹理）、BG1 绑 material / emissive 视图、原变体、只绑组 0/1', () => {
    const h = makeHarness();
    const gb = makeGBufferFake();
    const pass = new LightingPass(h.ctx, gb, 'bgra8unorm');
    pass.prepare();
    expect(lastModule(h)).toBe(LIGHTING_SHADER);
    expect(lastLayout(h).bindGroupLayouts).toHaveLength(2);
    const bgl1 = lastLayout(h).bindGroupLayouts[1];
    expect(bindingsOf(bgl1)).toEqual([0, 1, 2, 3, 4, 5, 6]);
    expect(bgl1.entries[5]).toMatchObject({ binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } });
    expect(bgl1.entries[6]).toMatchObject({ binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } });
    const bg1 = lastBg(h, 'Lighting.BG1');
    expect(bindingsOf(bg1)).toEqual([0, 1, 2, 3, 4, 5, 6]);
    expect(bg1.entries[5].resource).toBe(gb.textures.materialView);
    expect(bg1.entries[6].resource).toBe(gb.textures.emissiveView);
    // PbrParams UBO 恒建、初值 iblScale = 1
    expect(h.buffers.find((b) => b.label === 'LightingPass.PbrParamsUBO')!.size).toBe(PBR_PARAMS_UBO_BYTES);
    expect(Array.from(pbrWrites(h)[0].f32)).toEqual([1, 0, 0, 0]);
    const { encoder, renderPasses } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView, 1.0);
    expect(renderPasses[0].setBindGroup.mock.calls.map((c) => c[0])).toEqual([0, 1]);
  });

  it('setPbrActive(true)：管线重建为 pbr 变体，无阴影 → 4 组（索引 2 占位）+ 组 3 = [11]，execute 绑 0/1/2/3', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.prepare();
    const pipelinesBefore = h.pipelines.length;
    pass.setPbrActive(true);
    expect(h.pipelines.length).toBe(pipelinesBefore + 1);
    expect(lastModule(h)).toBe(selectLightingShader(false, false, false, false, false, { pbr: true }));
    const layout = lastLayout(h);
    expect(layout.bindGroupLayouts).toHaveLength(4);
    expect(layout.bindGroupLayouts[2].label).toBe('Lighting.BGL2Placeholder');
    const bgl3 = layout.bindGroupLayouts[3];
    expect(bgl3.label).toBe('Lighting.BGL3');
    expect(bindingsOf(bgl3)).toEqual([11]);
    expect(bgl3.entries[0]).toMatchObject({
      binding: LIGHTING_GROUP3_BINDINGS.pbrParamsUbo,
      visibility: GPUShaderStage.FRAGMENT,
      buffer: { type: 'uniform', minBindingSize: PBR_PARAMS_UBO_BYTES },
    });
    const bg3 = lastBg(h, 'Lighting.BG3');
    expect(bg3.layout).toBe(bgl3);
    expect(bindingsOf(bg3)).toEqual([11]);
    expect((bg3.entries[0].resource as { buffer: { label?: string } }).buffer.label).toBe('LightingPass.PbrParamsUBO');
    const { encoder, renderPasses } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView, 1.0);
    const calls = renderPasses[0].setBindGroup.mock.calls;
    expect(calls.map((c) => c[0])).toEqual([0, 1, 2, 3]);
    expect(calls[2][1].label).toBe('Lighting.BG2Placeholder');
    expect(calls[3][1]).toBe(bg3);
    // 同值早退；摘除回到 2 组原变体
    const n = h.pipelines.length;
    pass.setPbrActive(true);
    expect(h.pipelines.length).toBe(n);
    pass.setPbrActive(false);
    expect(lastLayout(h).bindGroupLayouts).toHaveLength(2);
    expect(lastModule(h)).toBe(LIGHTING_SHADER);
    const r2 = makeEncoder();
    pass.execute(r2.encoder, {} as GPUTextureView, 1.0);
    expect(r2.renderPasses[0].setBindGroup.mock.calls.map((c) => c[0])).toEqual([0, 1]);
  });

  it('pbr + AP（hasSky）/ 阴影 / HDR 线性：变体、组 2 归属、BGL3 并集与目标格式', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'rgba16float');
    pass.setPbrActive(true);
    pass.setAerialSource(AERIAL_SRC);
    expect(lastModule(h)).toBe(selectLightingShader(false, false, false, true, false, { pbr: true }));
    expect(bindingsOf(lastLayout(h).bindGroupLayouts[3])).toEqual([4, 5, 6, 7, 11]);
    expect(lastLayout(h).bindGroupLayouts[2].label).toBe('Lighting.BGL2Placeholder');
    pass.setShadowSource(SHADOW_SRC);
    expect(lastLayout(h).bindGroupLayouts[2].label).toBe('Lighting.BGL2');
    expect(lastModule(h)).toBe(selectLightingShader(false, true, false, true, false, { pbr: true }));
    pass.setHdrOutput(true, true);
    expect(lastModule(h)).toBe(selectLightingShader(true, true, false, true, false, { linear: true, pbr: true }));
    pass.setHdrOutput(true, false);
    expect(lastModule(h)).toBe(selectLightingShader(true, true, false, true, false, { pbr: true }));
  });

  it('setPbrIblScale：只写 PbrParams UBO（不重建管线）；同值 / NaN 不写', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.prepare();
    pass.setPbrActive(true);
    const pipelinesBefore = h.pipelines.length;
    const writesBefore = pbrWrites(h).length;
    pass.setPbrIblScale(0.5);
    expect(h.pipelines.length).toBe(pipelinesBefore);
    expect(pbrWrites(h).length).toBe(writesBefore + 1);
    expect(Array.from(pbrWrites(h)[pbrWrites(h).length - 1].f32)).toEqual([0.5, 0, 0, 0]);
    pass.setPbrIblScale(0.5);
    expect(pbrWrites(h).length).toBe(writesBefore + 1);
    pass.setPbrIblScale(Number.NaN);
    expect(pbrWrites(h).length).toBe(writesBefore + 1);
    pass.setPbrIblScale(0);
    expect(Array.from(pbrWrites(h)[pbrWrites(h).length - 1].f32)).toEqual([0, 0, 0, 0]);
  });

  it('resize → 重建的 Lighting.BG1 换成新 G-Buffer 的 material / emissive 视图（binding 5 / 6）', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    pass.setPbrActive(true);
    const gbNew = makeGBufferFake();
    (pass as unknown as { _gbufferPass: GBufferPass })._gbufferPass = gbNew;
    const before = h.bindGroups.length;
    pass.resize(1920, 1080);
    const added = h.bindGroups.slice(before);
    expect(added).toHaveLength(1);
    expect(added[0].label).toBe('Lighting.BG1');
    expect(bindingsOf(added[0])).toEqual([0, 1, 2, 3, 4, 5, 6]);
    expect(added[0].entries[5].resource).toBe(gbNew.textures.materialView);
    expect(added[0].entries[6].resource).toBe(gbNew.textures.emissiveView);
    expect(added[0].layout).toBe(lastLayout(h).bindGroupLayouts[1]);
  });

  it('destroy 释放 PbrParams UBO', () => {
    const h = makeHarness();
    const pass = new LightingPass(h.ctx, makeGBufferFake(), 'bgra8unorm');
    const ubo = h.buffers.find((b) => b.label === 'LightingPass.PbrParamsUBO')!;
    pass.destroy();
    expect(ubo.destroy).toHaveBeenCalledTimes(1);
  });
});
