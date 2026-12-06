/**
 * transparentBlendOnTop.spec.ts – 半透明「压顶混合」（2026-12-07，119 页河流线被集水区填充冲淡）
 *
 * 现象：119 页水文模式，α 0.95 的蓝色河流矢量线压在 α 0.5 的橙色集水区填充上，线色从
 * (52,157,246)（无填充时）变成 (95,163,212)（真机逐像素实测 93–97 / 162–165 / 210–214）——线没丢、
 * 也没被深度测试吃掉，是被 WBOIT（Weighted Blended Order-Independent Transparency，加权混合的
 * 顺序无关透明）的合成「按 α²·f(z) 加权求平均」冲淡：fs_accum 的 accum = c·α·weight 而 weight 自身
 * 已含 α，同深度的两层各按 α² 占比混色，线里掺了约 22% 的填充色。
 * 线只比面高 1.5 m，权重函数 w(z) 在这个深度差上分不出先后，没法靠权重修。
 *
 * 修复：`Primitive.blendOnTop`（实体 `polyline.blendOnTop` 透传）——声明的半透明图元不进
 * WBOIT 累积，TransparentPass 在合成之后用普通 alpha 混合把它们画在全部 WBOIT 层之上
 * （着色器入口 fs_blend / fs_blend_unlit，四条压顶管线 lit / unlit × less / always）。
 * 缺省关：没有压顶图元时 execute 退化为原来的「累积 + 合成」两段，逐像素不变。
 *
 * 本 spec 钉住：① 根因数值参考（WBOIT 加权平均 vs 压顶混合）② 着色器入口 ③ 四条压顶管线
 * ④ execute 分组路由（缺省路径不变）⑤ 实体 polyline.blendOnTop 透传。
 */
import { describe, expect, it, vi } from 'vitest';
import { TransparentPass } from '../../src/scene/passes/TransparentPass';
import {
  TRANSPARENT_ACCUMULATION_ENTRY_POINT,
  TRANSPARENT_ACCUMULATION_SHADER,
  TRANSPARENT_BLEND_ENTRY_POINT,
  TRANSPARENT_BLEND_UNLIT_ENTRY_POINT,
  TRANSPARENT_UNLIT_ENTRY_POINT,
} from '../../src/shaders/TransparentShader';
import { Primitive, PrimitiveCollection } from '../../src/scene/Primitive';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity } from '../../src/dataSource/Entity';
import { Cartesian3 } from '../../src/math/Cartesian3';
import type { Context } from '../../src/renderer/Context';

// node 无 WebGPU 全局：构造只读位标志常量，stub 即可（与 transparentImaging.spec 同款）。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUColorWrite', { RED: 4 });
vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2 });

// ── 工具：着色器源码 ─────────────────────────────────────────────────────────

function stripComments(wgsl: string): string {
  return wgsl.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
}

function functionSource(code: string, name: string): string {
  const start = code.indexOf(`fn ${name}(`);
  if (start < 0) throw new Error(`缺少函数 fn ${name}(`);
  let depth = 0;
  for (let i = code.indexOf('{', start); i < code.length; i++) {
    if (code[i] === '{') depth++;
    else if (code[i] === '}') {
      depth--;
      if (depth === 0) return code.slice(start, i + 1);
    }
  }
  throw new Error(`fn ${name}( 的花括号不配对`);
}

function bodyOf(code: string, name: string): string {
  const fn = functionSource(code, name);
  return fn.slice(fn.indexOf('{') + 1, fn.length - 1);
}

// ── ① 根因数值参考：CPU 复算 fs_accum / fs_composite 的式子 ──────────────────

/** 着色器 wboitWeight(depth, alpha)：alpha · clamp(10 / (1e-5 + (z/5)² + (z/200)⁶), 1e-2, 3e3)。 */
function wboitWeight(depth: number, alpha: number): number {
  return alpha * Math.max(1e-2, Math.min(3e3, 10.0 / (1e-5 + (depth / 5.0) ** 2 + (depth / 200.0) ** 6)));
}

interface Layer { color: [number, number, number]; alpha: number; depth: number }

/**
 * WBOIT 合成（逐式对应 fs_accum + fs_composite）：weight = wboitWeight(z, α) = α·f(z)；
 * accum += (c·α·weight, α·weight) = (c·α²·f, α²·f)——**各层按 α² 加权**；reveal = Π(1 − α)；
 * avg = accum.rgb / accum.a；final = avg·(1 − reveal) + dst·reveal。
 */
function wboitComposite(layers: Layer[], dst: [number, number, number]): [number, number, number] {
  let ar = 0, ag = 0, ab = 0, aa = 0, reveal = 1;
  for (const l of layers) {
    const w = wboitWeight(l.depth, l.alpha);
    ar += l.color[0] * l.alpha * w; ag += l.color[1] * l.alpha * w; ab += l.color[2] * l.alpha * w; aa += l.alpha * w;
    reveal *= (1 - l.alpha);
  }
  const k = 1 - reveal;
  return [(ar / aa) * k + dst[0] * reveal, (ag / aa) * k + dst[1] * reveal, (ab / aa) * k + dst[2] * reveal];
}

/** 普通 alpha 混合（从后往前）。 */
function alphaBlend(layers: Layer[], dst: [number, number, number]): [number, number, number] {
  let c = dst;
  for (const l of [...layers].sort((a, b) => b.depth - a.depth)) {
    c = [l.color[0] * l.alpha + c[0] * (1 - l.alpha), l.color[1] * l.alpha + c[1] * (1 - l.alpha), l.color[2] * l.alpha + c[2] * (1 - l.alpha)];
  }
  return c;
}

const FILL: Layer = { color: [255 / 255, 179 / 255, 71 / 255], alpha: 0.5, depth: 0.9 };      // 119 页集水区 ORANGE_PALETTE α 0.5
const LINE: Layer = { color: [0.2, 0.63, 1.0], alpha: 0.95, depth: 0.9 };                   // 119 页河流线
const IMAGERY: [number, number, number] = [80 / 255, 90 / 255, 80 / 255];
const to255 = (c: [number, number, number]) => c.map((v) => Math.round(v * 255)) as [number, number, number];

// ── 记录型假 device / 编码器（transparentImaging.spec 同款）──────────────────

interface RecordedPipeline { label: string; desc: GPURenderPipelineDescriptor }

interface Harness {
  context: Context;
  pipelines: RecordedPipeline[];
  layouts: GPUPipelineLayoutDescriptor[];
}

function makeHarness(w = 1600, h = 900): Harness {
  const pipelines: RecordedPipeline[] = [];
  const layouts: GPUPipelineLayoutDescriptor[] = [];
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', size: d.size }),
    createSampler: () => ({}),
    createTexture: (d: GPUTextureDescriptor) => ({ label: d.label, createView: () => ({ texture: d.label }), destroy: () => undefined }),
    createShaderModule: (d: GPUShaderModuleDescriptor) => ({ code: d.code }),
    createBindGroupLayout: () => ({ bgl: true }),
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => { layouts.push(d); return { layout: true, d }; },
    createBindGroup: () => ({ bindGroup: true }),
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      const p = { label: d.label ?? '', desc: d, getBindGroupLayout: () => ({}) };
      pipelines.push(p);
      return p;
    },
    queue: { writeTexture: () => undefined },
  } as unknown as GPUDevice;
  const context = {
    device, drawingBufferWidth: w, drawingBufferHeight: h, writeBuffer: () => undefined, createSampler: () => ({}),
  } as unknown as Context;
  return { context, pipelines, layouts };
}

interface RenderPassRecord { label: string; pipelines: string[]; attachments: unknown }

function makeEncoder(): { encoder: GPUCommandEncoder; passes: RenderPassRecord[] } {
  const passes: RenderPassRecord[] = [];
  let current: RenderPassRecord | null = null;
  const pass = {
    setPipeline: (p: { label?: string }) => { current!.pipelines.push(p.label ?? ''); },
    setBindGroup: () => undefined,
    setVertexBuffer: () => undefined,
    setIndexBuffer: () => undefined,
    drawIndexed: (n: number) => { current!.pipelines.push(`draw:${n}`); },
    draw: (n: number) => { current!.pipelines.push(`draw:${n}`); },
    end: () => { current = null; },
  };
  const encoder = {
    beginRenderPass: (d: GPURenderPassDescriptor) => {
      current = { label: d.label ?? '', pipelines: [], attachments: { color: d.colorAttachments, depth: d.depthStencilAttachment } };
      passes.push(current);
      return pass;
    },
  } as unknown as GPUCommandEncoder;
  return { encoder, passes };
}

const QUAD_VERTICES = Float32Array.from([
  0, 0, 1, 0, 0, 1, 0, 0,
  1, 0, 1, 0, 0, 1, 1, 0,
  1, 1, 1, 0, 0, 1, 1, 1,
  0, 1, 1, 0, 0, 1, 0, 1,
]);
const QUAD_INDICES = Uint32Array.from([0, 1, 2, 0, 2, 3]);

function makePrimitive(context: Context, opts: { unlit?: boolean; alwaysPassDepth?: boolean; blendOnTop?: boolean } = {}): Primitive {
  const prim = new Primitive(context, {
    vertices: QUAD_VERTICES, indices: QUAD_INDICES, translucent: true, unlit: opts.unlit ?? false,
    ...(opts.blendOnTop !== undefined ? { blendOnTop: opts.blendOnTop } : {}),
  });
  if (opts.alwaysPassDepth) prim.alwaysPassDepth = true;
  return prim;
}

function makePass(h: Harness, prims: Primitive[], outputFormat: GPUTextureFormat = 'rgba16float'): TransparentPass {
  const collection = new PrimitiveCollection();
  const pass = new TransparentPass(h.context, { getDepthView: () => ({ depth: true }) } as never, collection, 1600, 900, outputFormat);
  pass.prepare();
  for (const p of prims) {
    p.buildTransparentBindGroups(pass.accumulationPipeline!, {} as GPUBuffer, {} as GPUBindGroupLayout);
    collection.add(p);
  }
  return pass;
}

const ACCUM = { lit: 'TransparentAccumPipeline', litAlways: 'TransparentAccumPipelineAlways', unlit: 'TransparentUnlitAccumPipeline', unlitAlways: 'TransparentUnlitAccumPipelineAlways' } as const;
const BLEND = { lit: 'TransparentBlendPipeline', litAlways: 'TransparentBlendPipelineAlways', unlit: 'TransparentUnlitBlendPipeline', unlitAlways: 'TransparentUnlitBlendPipelineAlways' } as const;

// ── ① 根因 ───────────────────────────────────────────────────────────────────

describe('① 根因：WBOIT 按 α² 加权平均，α 0.95 的线压在 α 0.5 的面上被掺进约 22% 面色', () => {
  it('数值参考：同深度两层 → (95,163,212)（真机实测 93–97 / 162–165 / 210–214）；普通 alpha 混合 → (57,159,246)（线本色）', () => {
    const washed = to255(wboitComposite([FILL, LINE], IMAGERY));
    expect(washed).toEqual([95, 163, 212]);
    // 与 2026-12-07 真机逐像素实测（119 页基线：河流线在填充内 (93,162,210) / (97,165,214)）逐通道差 ≤ 2
    for (const measured of [[93, 162, 210], [97, 165, 214]] as const) {
      expect(Math.abs(washed[0] - measured[0])).toBeLessThanOrEqual(2);
      expect(Math.abs(washed[1] - measured[1])).toBeLessThanOrEqual(2);
      expect(Math.abs(washed[2] - measured[2])).toBeLessThanOrEqual(2);
    }
    // 掺色比例（α² 加权）：0.5² / (0.5² + 0.95²) ≈ 21.7% 的面色
    expect(FILL.alpha ** 2 / (FILL.alpha ** 2 + LINE.alpha ** 2)).toBeCloseTo(0.2169, 3);
    // 只有填充的像素 (168,135,76)：真机实测 165–170 / 130–135 / 70–76
    expect(to255(wboitComposite([FILL], IMAGERY))).toEqual([168, 135, 76]);
    const onTop = to255(alphaBlend([FILL, LINE], IMAGERY));
    expect(onTop).toEqual([57, 159, 246]);
    // 与「没有面」时的线色（WBOIT 单层）几乎相同：压顶 = 线本色
    const lineOnly = to255(wboitComposite([LINE], IMAGERY));
    expect(lineOnly).toEqual([52, 157, 246]);
    expect(Math.abs(onTop[2] - lineOnly[2])).toBeLessThanOrEqual(2);
    expect(Math.abs(onTop[0] - lineOnly[0])).toBeLessThanOrEqual(5);
  });

  it('权重函数分不出 1.5 m 的深度差：7 km 机位下线 / 面的 NDC 深度差 ≈ 2e-5，权重只差 α 之比', () => {
    // near = 0.1 × 海拔（7 km → 700 m），标准 Z：depth = 1 − near / z；1.5 m 的差在 7 km 处
    const near = 700, far = 418_000;
    const b = (near * far) / (far - near);
    const zFill = 7000, zLine = 7000 - 1.5;
    const dFill = 1 - b / zFill, dLine = 1 - b / zLine;
    expect(Math.abs(dFill - dLine)).toBeLessThan(3e-5);
    const ratio = wboitWeight(dLine, LINE.alpha) / wboitWeight(dFill, FILL.alpha);
    expect(ratio).toBeCloseTo(LINE.alpha / FILL.alpha, 3); // 1.90009：深度项贡献 < 1e-4，只剩 α 之比
    expect(ratio - LINE.alpha / FILL.alpha).toBeLessThan(1e-3);
  });
});

// ── ② 着色器入口 ─────────────────────────────────────────────────────────────

describe('② TransparentShader 压顶混合入口 fs_blend / fs_blend_unlit', () => {
  it('两个入口存在，输出普通 rgba 片元（@location(0) vec4），不写 accum / reveal', () => {
    expect(TRANSPARENT_BLEND_ENTRY_POINT).toBe('fs_blend');
    expect(TRANSPARENT_BLEND_UNLIT_ENTRY_POINT).toBe('fs_blend_unlit');
    const code = stripComments(TRANSPARENT_ACCUMULATION_SHADER);
    expect(code).toContain(`@fragment\nfn ${TRANSPARENT_BLEND_ENTRY_POINT}(in: VSOut) -> @location(0) vec4<f32> {`);
    expect(code).toContain(`@fragment\nfn ${TRANSPARENT_BLEND_UNLIT_ENTRY_POINT}(in: VSOut) -> @location(0) vec4<f32> {`);
    for (const name of [TRANSPARENT_BLEND_ENTRY_POINT, TRANSPARENT_BLEND_UNLIT_ENTRY_POINT]) {
      const body = bodyOf(code, name);
      expect(body, name).not.toContain('out.accum');
      expect(body, name).not.toContain('out.reveal');
      expect(body, name).not.toContain('wboitWeight');
    }
    // 累积入口文本不受影响（fs_accum / fs_accum_unlit 仍是 WBOIT 输出）
    expect(bodyOf(code, TRANSPARENT_ACCUMULATION_ENTRY_POINT)).toContain('out.accum  = vec4<f32>(litColor * alpha * weight, alpha * weight);');
    expect(bodyOf(code, TRANSPARENT_UNLIT_ENTRY_POINT)).toContain('out.reveal = alpha;');
    expect(code.match(/fn wboitWeight\(/g)).toHaveLength(1);
    expect(code.match(/struct FSOut \{/g)).toHaveLength(1);
  });

  it('fs_blend 的颜色规则与 fs_accum 逐式相同（ribbon 原色 / 普通网格乘固定光向 Lambert），α 原样输出', () => {
    const code = stripComments(TRANSPARENT_ACCUMULATION_SHADER);
    const blend = bodyOf(code, TRANSPARENT_BLEND_ENTRY_POINT);
    const accum = bodyOf(code, TRANSPARENT_ACCUMULATION_ENTRY_POINT);
    const colorRules = [
      'let alpha     = material.baseColor.a;',
      'let color     = material.baseColor.rgb;',
      'let L       = normalize(vec3<f32>(0.5, 1.0, 0.3));',
      'let NdotL   = max(dot(normalize(in.worldNormal), L), 0.0) * 0.8 + 0.2;',
      'let litColor = select(color, color * NdotL, material.screenHalfWidthPx <= 0.0);',
    ];
    for (const line of colorRules) {
      expect(blend, line).toContain(line);
      expect(accum, line).toContain(line);
    }
    expect(blend).toContain('return vec4<f32>(litColor, alpha);');
    expect(blend).not.toContain('* weight');
  });

  it('fs_blend_unlit 原色输出：不读法线 / 不算明暗', () => {
    const body = bodyOf(stripComments(TRANSPARENT_ACCUMULATION_SHADER), TRANSPARENT_BLEND_UNLIT_ENTRY_POINT);
    expect(body).toContain('return material.baseColor;');
    expect(body).not.toContain('worldNormal');
    expect(body).not.toContain('NdotL');
    expect(body).not.toContain('normalize(');
  });

  it('压顶入口用的顶点输出结构与累积入口同一份（VSOut / MaterialUniforms 只声明一次）', () => {
    const code = stripComments(TRANSPARENT_ACCUMULATION_SHADER);
    expect(code.match(/struct VSOut \{/g)).toHaveLength(1);
    expect(code.match(/struct MaterialUniforms \{/g)).toHaveLength(1);
    expect(code.match(/fn vs_main\(/g)).toHaveLength(1);
    expect(code.match(/@fragment/g)).toHaveLength(4); // fs_accum / fs_accum_unlit / fs_blend / fs_blend_unlit
  });
});

// ── ③ 四条压顶管线 ───────────────────────────────────────────────────────────

describe('③ TransparentPass 压顶管线：lit / unlit × less / always，普通 alpha 混合，目标 = 场景颜色输出', () => {
  function byLabel(h: Harness, label: string): RecordedPipeline {
    const p = h.pipelines.find((x) => x.label === label);
    if (!p) throw new Error(`缺少管线 ${label}`);
    return p;
  }

  it('prepare() 建 4 条压顶管线：入口与深度比较四选一，单目标、src-alpha 混合、不写深度', () => {
    const h = makeHarness();
    makePass(h, []);
    const expectBlend = (label: string, entryPoint: string, depthCompare: string) => {
      const p = byLabel(h, label);
      const frag = p.desc.fragment as GPUFragmentState;
      expect(frag.entryPoint, label).toBe(entryPoint);
      const targets = frag.targets as GPUColorTargetState[];
      expect(targets, label).toHaveLength(1);
      expect(targets[0].format, label).toBe('rgba16float'); // = 构造时给的场景颜色输出格式
      expect(targets[0].blend, label).toEqual({
        color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      });
      expect(p.desc.depthStencil, label).toEqual({ format: 'depth32float', depthWriteEnabled: false, depthCompare });
      expect(p.desc.primitive, label).toEqual({ topology: 'triangle-list', cullMode: 'none' });
    };
    expectBlend(BLEND.lit, TRANSPARENT_BLEND_ENTRY_POINT, 'less');
    expectBlend(BLEND.litAlways, TRANSPARENT_BLEND_ENTRY_POINT, 'always');
    expectBlend(BLEND.unlit, TRANSPARENT_BLEND_UNLIT_ENTRY_POINT, 'less');
    expectBlend(BLEND.unlitAlways, TRANSPARENT_BLEND_UNLIT_ENTRY_POINT, 'always');
    // 四条累积管线照旧：仍是 WBOIT 的双目标（accum + reveal），与压顶管线的单目标相区别
    expect((byLabel(h, ACCUM.lit).desc.fragment as GPUFragmentState).targets).toHaveLength(2);
    expect((byLabel(h, ACCUM.lit).desc.fragment as GPUFragmentState).entryPoint).toBe(TRANSPARENT_ACCUMULATION_ENTRY_POINT);
  });

  it('压顶四条与累积四条共用同一个 GPUPipelineLayout 对象和同一个着色器模块、同一份顶点阶段', () => {
    const h = makeHarness();
    makePass(h, []);
    const d = (label: string) => byLabel(h, label).desc;
    const lit = d(ACCUM.lit);
    for (const label of Object.values(BLEND)) {
      expect(d(label).layout, label).toBe(lit.layout);
      expect((d(label).vertex as GPUVertexState).module, label).toBe((lit.vertex as GPUVertexState).module);
      expect(JSON.stringify(d(label).vertex), label).toBe(JSON.stringify(lit.vertex));
      expect(JSON.stringify(d(label).primitive), label).toBe(JSON.stringify(lit.primitive));
    }
    expect(d(BLEND.lit).depthStencil).toEqual(lit.depthStencil);
    expect(d(BLEND.litAlways).depthStencil).toEqual(d(ACCUM.litAlways).depthStencil);
    // 不多建 layout：累积 1 次 + 合成 1 次（压顶复用累积的）
    expect(h.layouts).toHaveLength(2);
    // 管线总数：累积 4 + 压顶 4 + 合成 1
    expect(h.pipelines).toHaveLength(9);
  });

  it('setTargetFormat 只重建目标 = 场景输出的管线（合成 + 压顶四条）：格式跟着变，累积四条对象不变', () => {
    const h = makeHarness();
    const pass = makePass(h, [], 'rgba16float');
    const before = new Map(h.pipelines.map((p) => [p.label, p]));
    const countBefore = h.pipelines.length;
    pass.setTargetFormat('bgra8unorm');
    // 同格式幂等：不再建任何管线
    pass.setTargetFormat('bgra8unorm');
    expect(h.pipelines.length).toBe(countBefore + 5);
    const latest = (label: string) => [...h.pipelines].reverse().find((p) => p.label === label)!;
    for (const label of Object.values(BLEND)) {
      expect(latest(label), label).not.toBe(before.get(label));
      expect(((latest(label).desc.fragment as GPUFragmentState).targets as GPUColorTargetState[])[0].format, label).toBe('bgra8unorm');
    }
    expect(latest('TransparentCompositePipeline')).not.toBe(before.get('TransparentCompositePipeline'));
    for (const label of Object.values(ACCUM)) expect(latest(label), label).toBe(before.get(label));
    // 压顶复用累积的 layout（不新建）；合成管线每次重建各建一次自己的 layout（既有行为）：
    // prepare 时累积 1 + 合成 1，改格式后合成 +1
    expect(h.layouts).toHaveLength(3);
  });
});

// ── ④ execute 分组路由 ───────────────────────────────────────────────────────

describe('④ TransparentPass.execute：按 Primitive.blendOnTop 分两组，缺省路径不变', () => {
  it('缺省（没有压顶图元）：只有累积 + 合成两段，与此前相同', () => {
    const h = makeHarness();
    const pass = makePass(h, [makePrimitive(h.context, { unlit: true }), makePrimitive(h.context)]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView);
    expect(passes.map((p) => p.label)).toEqual(['Transparent Accumulation Pass', 'Transparent Composite Pass']);
    expect(passes[0].pipelines).toEqual([ACCUM.unlit, 'draw:6', ACCUM.lit, 'draw:6']);
    expect(passes[1].pipelines).toEqual(['TransparentCompositePipeline', 'draw:3']);
  });

  it('混合：未声明进累积 / 合成，声明的在合成之后单独一段，按 unlit / alwaysPassDepth 选压顶管线，各画一次', () => {
    const h = makeHarness();
    const oitLit = makePrimitive(h.context);
    const topLit = makePrimitive(h.context, { blendOnTop: true });
    const topUnlit = makePrimitive(h.context, { unlit: true, blendOnTop: true });
    const oitUnlit = makePrimitive(h.context, { unlit: true });
    const topUnlitAlways = makePrimitive(h.context, { unlit: true, alwaysPassDepth: true, blendOnTop: true });
    const topLitAlways = makePrimitive(h.context, { alwaysPassDepth: true, blendOnTop: true });
    const pass = makePass(h, [oitLit, topLit, topUnlit, oitUnlit, topUnlitAlways, topLitAlways]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, 'scene-color' as unknown as GPUTextureView);
    expect(passes.map((p) => p.label)).toEqual(['Transparent Accumulation Pass', 'Transparent Composite Pass', 'Transparent Blend-On-Top Pass']);
    expect(passes[0].pipelines).toEqual([ACCUM.lit, 'draw:6', ACCUM.unlit, 'draw:6']);
    expect(passes[1].pipelines).toEqual(['TransparentCompositePipeline', 'draw:3']);
    // 压顶段：保持加入顺序，四条管线各走各的
    expect(passes[2].pipelines).toEqual([BLEND.lit, 'draw:6', BLEND.unlit, 'draw:6', BLEND.unlitAlways, 'draw:6', BLEND.litAlways, 'draw:6']);
  });

  it('压顶段画在场景颜色目标上（load 合成结果），深度附件 = G-Buffer 只读；不碰 accum / reveal', () => {
    const h = makeHarness();
    const pass = makePass(h, [makePrimitive(h.context, { blendOnTop: true })]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, 'scene-color' as unknown as GPUTextureView);
    expect(passes).toHaveLength(1);
    const p = passes[0];
    expect(p.label).toBe('Transparent Blend-On-Top Pass');
    const att = p.attachments as { color: GPUColorAttachment[]; depth: GPUDepthStencilAttachment };
    expect(att.color).toHaveLength(1);
    expect(att.color[0].view).toBe('scene-color');
    expect(att.color[0].loadOp).toBe('load');
    expect(att.color[0].storeOp).toBe('store');
    expect(att.depth.depthReadOnly).toBe(true);
    expect(att.depth.depthLoadOp).toBeUndefined();
    expect(att.depth.depthStoreOp).toBeUndefined();
    expect(p.pipelines).toEqual([BLEND.lit, 'draw:6']);
  });

  it('只有压顶图元时不开累积 / 合成（合成对空 accum 等价于不动）', () => {
    const h = makeHarness();
    const a = makePrimitive(h.context, { blendOnTop: true });
    const b = makePrimitive(h.context, { unlit: true, blendOnTop: true });
    // 事后改字段同样生效（实体可视化器的写法）
    b.blendOnTop = true;
    a.blendOnTop = false;
    a.blendOnTop = true;
    const pass = makePass(h, [a, b]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView);
    expect(passes.map((p) => p.label)).toEqual(['Transparent Blend-On-Top Pass']);
    expect(passes[0].pipelines).toEqual([BLEND.lit, 'draw:6', BLEND.unlit, 'draw:6']);
  });

  it('show=false 的压顶图元不画；压顶图元不会漏进累积段；全部不可见时早退', () => {
    const h = makeHarness();
    const shown = makePrimitive(h.context, { blendOnTop: true });
    const hidden = makePrimitive(h.context, { blendOnTop: true });
    hidden.show = false;
    const pass = makePass(h, [shown, hidden]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView);
    expect(passes.map((p) => p.label)).toEqual(['Transparent Blend-On-Top Pass']);
    expect(passes[0].pipelines).toEqual([BLEND.lit, 'draw:6']);
    shown.show = false;
    const e2 = makeEncoder();
    pass.execute(e2.encoder, {} as GPUTextureView);
    expect(e2.passes).toHaveLength(0);
  });

  it('相邻同管线压顶图元不重复 setPipeline', () => {
    const h = makeHarness();
    const pass = makePass(h, [
      makePrimitive(h.context, { blendOnTop: true }), makePrimitive(h.context, { blendOnTop: true }),
      makePrimitive(h.context, { unlit: true, blendOnTop: true }),
    ]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView);
    expect(passes[0].pipelines).toEqual([BLEND.lit, 'draw:6', 'draw:6', BLEND.unlit, 'draw:6']);
  });
});

// ── ⑤ 实体 polyline.blendOnTop 透传 ──────────────────────────────────────────

/** Proxy device：任意方法调用返回空对象（Primitive 构造足够，无真实 GPU；entityDistanceGates.spec 同款）。 */
function stubContext(): Context {
  const device = new Proxy({}, {
    get: (_target, prop) => {
      if (prop === 'queue') {
        return { writeBuffer: () => undefined, copyExternalImageToTexture: () => undefined, writeTexture: () => undefined };
      }
      return () => ({ label: String(prop), destroy: () => undefined });
    },
  }) as unknown as GPUDevice;
  return { device, writeBuffer: () => undefined, createSampler: () => ({ label: 'stub-sampler' }) } as unknown as Context;
}

function polylinePrimitives(polyline: Record<string, unknown>): Primitive[] {
  const collection = new EntityCollection();
  collection.add(new Entity({
    polyline: { positions: [new Cartesian3(1, 0, 0), new Cartesian3(0, 1, 0)], width: 2, ...polyline },
  }));
  const added: Primitive[] = [];
  const host: EntityVisualizerHost = {
    primitives: { remove: () => undefined } as unknown as EntityVisualizerHost['primitives'],
    addPrimitive: (p) => added.push(p),
    addTransparentPrimitive: (p) => added.push(p),
    camera: { position: new Cartesian3(1.1, 0, 0), frustum: { fov: 1 } },
    viewportHeightPx: 800,
  };
  new EntityVisualizer(stubContext(), collection, host).update(0.1);
  return added;
}

describe('⑤ 实体 polyline.blendOnTop → Primitive.blendOnTop（缺省 false）', () => {
  it('声明 true：折线图元 blendOnTop === true，且仍是半透明图元（走透明通道）', () => {
    const prims = polylinePrimitives({ blendOnTop: true });
    expect(prims).toHaveLength(1);
    expect(prims[0].blendOnTop).toBe(true);
    expect(prims[0].translucent).toBe(true);
  });

  it('不声明 / false：blendOnTop === false（既有页面逐像素不变）', () => {
    expect(polylinePrimitives({})[0].blendOnTop).toBe(false);
    expect(polylinePrimitives({ blendOnTop: false })[0].blendOnTop).toBe(false);
    expect(polylinePrimitives({ blendOnTop: undefined })[0].blendOnTop).toBe(false);
  });

  it('Primitive 构造选项 blendOnTop 生效，缺省 false；不透明图元置 true 也不进透明集合', () => {
    const h = makeHarness();
    expect(makePrimitive(h.context).blendOnTop).toBe(false);
    expect(makePrimitive(h.context, { blendOnTop: true }).blendOnTop).toBe(true);
    const opaque = new Primitive(h.context, { vertices: QUAD_VERTICES, indices: QUAD_INDICES, blendOnTop: true });
    const collection = new PrimitiveCollection();
    collection.add(opaque);
    expect(collection.transparent).toHaveLength(0);
    expect(collection.opaque).toHaveLength(1);
  });
});
