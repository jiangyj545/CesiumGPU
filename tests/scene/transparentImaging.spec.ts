/**
 * transparentImaging.spec.ts – 透明管线 × 影像（F 清单包 A，2026-12-06）
 *
 * 现象（122 页贴地细四边形「走透明 unlit 管线一个片元都不出」）的根因不是片元丢失，而是
 * 透明累积着色器 fs_accum 对所有普通网格无条件乘一个固定世界光向 (0.5, 1.0, 0.3) 的 Lambert，
 * 且无视 Primitive.unlit：武汉正俯视的贴地图元（法线 = 径向）系数 0.7255，线色 (159, 208, 255)
 * 被画成 (115, 151, 185)——实现方 / 检查方的像素分类器（r > 120 / r > 215）全部落选，判成「没画」。
 * 真机（基线，天地图影像）：透明 / 不透明两条路径像素集合逐点相同（红线 10434 = 10434 px），
 * 只是暗 27%；半透明填充的有效混合色同样只剩 72.55%（「白色 50%」实际 184.5）。
 *
 * 修复：TransparentShader 增加 unlit 累积入口 fs_accum_unlit（原色输出），TransparentPass 为
 * `Primitive.unlit === true` 的半透明图元建 unlit 累积管线并按图元路由；四条累积管线
 * （lit / unlit × less / always）共用同一个显式 GPUPipelineLayout。lit 入口文本与状态不变。
 *
 * 本 spec 钉住：① 根因（着色器结构 + 数值参考）② 四条管线与共享 layout ③ execute 路由
 * ④ 合成通道零重采样（「填充范围内底图发糊」= 对比度按 (1 − α) 缩放，不是重采样）。
 */
import { describe, expect, it, vi } from 'vitest';
import { TransparentPass } from '../../src/scene/passes/TransparentPass';
import {
  TRANSPARENT_ACCUMULATION_ENTRY_POINT,
  TRANSPARENT_ACCUMULATION_SHADER,
  TRANSPARENT_COMPOSITE_SHADER,
  TRANSPARENT_UNLIT_ENTRY_POINT,
} from '../../src/shaders/TransparentShader';
import { Primitive, PrimitiveCollection } from '../../src/scene/Primitive';
import { ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';
import type { Context } from '../../src/renderer/Context';

// node 无 WebGPU 全局：构造只读位标志常量，stub 即可（与 translucentPolygonHeight.spec 同款）。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUColorWrite', { RED: 4 });
vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2 });

// ── 工具：着色器源码 ─────────────────────────────────────────────────────────

/** 去掉行注释 / 块注释后的源码（断言不被注释里的示例文本干扰）。 */
function stripComments(wgsl: string): string {
  return wgsl.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
}

/** 取 `fn <name>(` 起到配对右花括号为止的函数源码（含签名行）。 */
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

/** 函数签名后、末尾右花括号前的函数体。 */
function bodyOf(code: string, name: string): string {
  const fn = functionSource(code, name);
  return fn.slice(fn.indexOf('{') + 1, fn.length - 1);
}

/**
 * 根因数值参考（CPU 复算 fs_accum 里的式子）：
 * `litColor = color × (max(dot(N, L), 0)·0.8 + 0.2)`，L = normalize(0.5, 1.0, 0.3)（ECEF 世界系
 * 常量），N = 归一化位置（122 页 pushVertex 写进法线槽的向量）。
 */
const FIXED_LIGHT_DIR = [0.5, 1.0, 0.3] as const;
function lambertFactor(normalX: number, normalY: number, normalZ: number): number {
  const L = FIXED_LIGHT_DIR;
  const ll = Math.hypot(L[0], L[1], L[2]);
  const ndotl = Math.max((normalX * L[0] + normalY * L[1] + normalZ * L[2]) / ll, 0);
  return ndotl * 0.8 + 0.2;
}
/** 归一化位置 = 贴地线网格顶点的法线（与 122 页 pushVertex 同式）。 */
function radialNormal(lonDeg: number, latDeg: number): [number, number, number] {
  const p: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(lonDeg, latDeg, 6, p);
  const len = Math.hypot(p[0], p[1], p[2]);
  return [p[0] / len, p[1] / len, p[2] / len];
}
const PAGE_LINE_COLOR = [159, 208, 255] as const; // 122 页 LINE_PALETTE[0]
const PAGE_CENTER = { lon: 114.305, lat: 30.540 } as const; // 122 页 CENTER

// ── 工具：记录型假 device / 编码器 ───────────────────────────────────────────

interface RecordedPipeline {
  label: string;
  desc: GPURenderPipelineDescriptor;
}

interface Harness {
  context: Context;
  pipelines: RecordedPipeline[];
  samplers: GPUSamplerDescriptor[];
  layouts: GPUPipelineLayoutDescriptor[];
  textures: GPUTextureDescriptor[];
}

function makeHarness(w = 1600, h = 900): Harness {
  const pipelines: RecordedPipeline[] = [];
  const samplers: GPUSamplerDescriptor[] = [];
  const layouts: GPUPipelineLayoutDescriptor[] = [];
  const textures: GPUTextureDescriptor[] = [];
  const recordSampler = (d: GPUSamplerDescriptor) => { samplers.push(d); return { sampler: d }; };
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', size: d.size }),
    createSampler: recordSampler,
    createTexture: (d: GPUTextureDescriptor) => { textures.push(d); return { label: d.label, createView: () => ({ texture: d.label }) }; },
    createShaderModule: (d: GPUShaderModuleDescriptor) => ({ code: d.code }),
    createBindGroupLayout: () => ({ bgl: true }),
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => { layouts.push(d); return { layout: true, d }; },
    createBindGroup: (d: GPUBindGroupDescriptor) => ({ bindGroup: true, d }),
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      const p = { label: d.label ?? '', desc: d, getBindGroupLayout: () => ({}) };
      pipelines.push(p);
      return p;
    },
    queue: { writeTexture: () => undefined },
  } as unknown as GPUDevice;
  const context = {
    device,
    drawingBufferWidth: w,
    drawingBufferHeight: h,
    writeBuffer: () => undefined,
    createSampler: recordSampler,
  } as unknown as Context;
  return { context, pipelines, samplers, layouts, textures };
}

interface RenderPassRecord {
  label: string;
  pipelines: string[];
  draws: number[];
}

function makeEncoder(): { encoder: GPUCommandEncoder; passes: RenderPassRecord[] } {
  const passes: RenderPassRecord[] = [];
  let current: RenderPassRecord | null = null;
  const pass = {
    setPipeline: (p: { label?: string }) => { current!.pipelines.push(p.label ?? ''); },
    setBindGroup: () => undefined,
    setVertexBuffer: () => undefined,
    setIndexBuffer: () => undefined,
    drawIndexed: (n: number) => { current!.draws.push(n); },
    draw: (n: number) => { current!.draws.push(n); },
    end: () => { current = null; },
  };
  const encoder = {
    beginRenderPass: (d: GPURenderPassDescriptor) => {
      current = { label: d.label ?? '', pipelines: [], draws: [] };
      passes.push(current);
      return pass;
    },
  } as unknown as GPUCommandEncoder;
  return { encoder, passes };
}

/** 一个 2 三角形的方块网格（8 float / 顶点：位置 3 + 法线 3 + uv 2）。 */
const QUAD_VERTICES = Float32Array.from([
  0, 0, 1, 0, 0, 1, 0, 0,
  1, 0, 1, 0, 0, 1, 1, 0,
  1, 1, 1, 0, 0, 1, 1, 1,
  0, 1, 1, 0, 0, 1, 0, 1,
]);
const QUAD_INDICES = Uint32Array.from([0, 1, 2, 0, 2, 3]);

function makePrimitive(context: Context, unlit: boolean, alwaysPassDepth = false): Primitive {
  const prim = new Primitive(context, {
    vertices: QUAD_VERTICES, indices: QUAD_INDICES, translucent: true, unlit,
  });
  prim.alwaysPassDepth = alwaysPassDepth;
  return prim;
}

/** 建一个已 prepare 的透明 pass，并把 prims 接进去（绑定组按 accumulationPipeline 的 BGL 建）。 */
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

const LIT_LABELS = ['TransparentAccumPipeline', 'TransparentAccumPipelineAlways'] as const;
const UNLIT_LABELS = ['TransparentUnlitAccumPipeline', 'TransparentUnlitAccumPipelineAlways'] as const;

// ── ① 根因 ───────────────────────────────────────────────────────────────────

describe('① 根因：透明累积着色器对普通网格乘 Lambert、且无视 unlit', () => {
  it('lit 入口 fs_accum 的 Lambert 光向取 transparentLightDir()（场景首盏方向光；未提供时回退固定光向 (0.5, 1.0, 0.3)）', () => {
    const code = stripComments(TRANSPARENT_ACCUMULATION_SHADER);
    const body = bodyOf(code, 'fs_accum');
    // 2026-12-07 起光向不再是写死的常量：未提供场景光（w ≤ 0.5）时回退到同一个固定光向 → 旧数值参考仍成立
    expect(body).toContain('let L       = transparentLightDir();');
    expect(body).not.toContain('normalize(vec3<f32>(0.5, 1.0, 0.3))');
    const helper = functionSource(code, 'transparentLightDir');
    expect(helper).toContain('if (sceneLight.direction.w > 0.5 && dot(d, d) > 1e-12) {');
    expect(helper).toContain('return normalize(-d);');
    expect(helper).toContain('return normalize(vec3<f32>(0.5, 1.0, 0.3));');
    expect(body).toContain('let NdotL   = max(dot(normalize(in.worldNormal), L), 0.0) * 0.8 + 0.2;');
    // 普通网格（screenHalfWidthPx == 0）走明暗；屏幕空间 ribbon 原色（旧契约不变）
    expect(body).toContain('let litColor = select(color, color * NdotL, material.screenHalfWidthPx <= 0.0);');
    expect(body).toContain('out.accum  = vec4<f32>(litColor * alpha * weight, alpha * weight);');
  });

  it('数值参考：122 页机位的 Lambert 系数 = 0.7255，线色 (159, 208, 255) → (115, 151, 185)（分类器全落选的「看不见」色）', () => {
    const [nx, ny, nz] = radialNormal(PAGE_CENTER.lon, PAGE_CENTER.lat);
    const k = lambertFactor(nx, ny, nz);
    expect(k).toBeCloseTo(0.7255, 3);
    const dimmed = PAGE_LINE_COLOR.map((c) => Math.round(c * k));
    expect(dimmed).toEqual([115, 151, 185]); // 基线真机实测的透明线均值色（交接文档 §2.3）
    // 该色落在实现方分类器（r > 120 && g > 170 && b > 200）与检查方分类器（r > 215）之外
    expect(dimmed[0] > 120).toBe(false);
    expect(dimmed[1] > 170).toBe(false);
    // 光向是常量：背光一侧的贴地图元系数只有 0.2（线暗到 1/5）——与场景太阳无关
    const L = FIXED_LIGHT_DIR;
    const ll = Math.hypot(L[0], L[1], L[2]);
    expect(lambertFactor(-L[0] / ll, -L[1] / ll, -L[2] / ll)).toBeCloseTo(0.2, 12);
    expect(lambertFactor(L[0] / ll, L[1] / ll, L[2] / ll)).toBeCloseTo(1.0, 12);
  });

  it('unlit 入口 fs_accum_unlit：原色输出，函数体不读法线 / 不算明暗（修复）', () => {
    const code = stripComments(TRANSPARENT_ACCUMULATION_SHADER);
    expect(TRANSPARENT_UNLIT_ENTRY_POINT).toBe('fs_accum_unlit');
    expect(TRANSPARENT_ACCUMULATION_ENTRY_POINT).toBe('fs_accum');
    expect(code).toContain(`@fragment\nfn ${TRANSPARENT_UNLIT_ENTRY_POINT}(in: VSOut) -> FSOut {`);
    const body = bodyOf(code, TRANSPARENT_UNLIT_ENTRY_POINT);
    expect(body).toContain('out.accum  = vec4<f32>(color * alpha * weight, alpha * weight);');
    expect(body).toContain('out.reveal = alpha;');
    expect(body).toContain('let weight = wboitWeight(depth, alpha);');
    expect(body).not.toContain('worldNormal');
    expect(body).not.toContain('NdotL');
    expect(body).not.toContain('normalize(');
    // 与 lit 入口同一个权重函数 / 同一组输出结构（只差明暗一项）
    expect(code.match(/fn wboitWeight\(/g)).toHaveLength(1);
    expect(code.match(/struct FSOut \{/g)).toHaveLength(1);
  });

  it('守卫自检：把 Lambert 项写回 unlit 入口 / 删掉 unlit 入口，都会被抓', () => {
    const check = (wgsl: string): string[] => {
      const problems: string[] = [];
      const c = stripComments(wgsl);
      if (!c.includes(`fn ${TRANSPARENT_UNLIT_ENTRY_POINT}(`)) problems.push('unlit 入口缺失');
      else {
        const b = bodyOf(c, TRANSPARENT_UNLIT_ENTRY_POINT);
        if (b.includes('NdotL') || b.includes('worldNormal')) problems.push('unlit 入口读了法线 / 明暗');
        if (!b.includes('vec4<f32>(color * alpha * weight, alpha * weight)')) problems.push('unlit 入口不是原色');
      }
      return problems;
    };
    expect(check(TRANSPARENT_ACCUMULATION_SHADER)).toEqual([]);
    // ① 退回「unlit 也乘明暗」：在 unlit 入口（模板字符串末尾的函数）的 accum 表达式里塞回 Lambert
    const TAIL = 'out.accum  = vec4<f32>(color * alpha * weight, alpha * weight);\n  out.reveal = alpha;\n\n  return out;\n}\n';
    expect(TRANSPARENT_ACCUMULATION_SHADER.endsWith(TAIL)).toBe(true);
    const mutated = TRANSPARENT_ACCUMULATION_SHADER.replace(
      TAIL,
      'out.accum  = vec4<f32>(color * (max(dot(normalize(in.worldNormal), normalize(vec3<f32>(0.5, 1.0, 0.3))), 0.0) * 0.8 + 0.2) * alpha * weight, alpha * weight);\n  out.reveal = alpha;\n\n  return out;\n}\n',
    );
    expect(mutated).not.toBe(TRANSPARENT_ACCUMULATION_SHADER);
    expect(check(mutated)).toContain('unlit 入口读了法线 / 明暗');
    // ② 入口改名（路由指向的入口不存在）
    const renamed = TRANSPARENT_ACCUMULATION_SHADER.replace(`fn ${TRANSPARENT_UNLIT_ENTRY_POINT}(`, 'fn fs_accum_renamed(');
    expect(renamed).not.toBe(TRANSPARENT_ACCUMULATION_SHADER);
    expect(check(renamed)).toContain('unlit 入口缺失');
  });
});

// ── ② 四条累积管线 ───────────────────────────────────────────────────────────

describe('② TransparentPass 累积管线：lit / unlit × less / always，共用同一个显式 layout', () => {
  it('prepare() 建 4 条累积管线：入口与深度比较四选一，lit 两条标签不变', () => {
    const h = makeHarness();
    const pass = makePass(h, []);
    const byLabel = (label: string): RecordedPipeline => {
      const p = h.pipelines.find((x) => x.label === label);
      if (!p) throw new Error(`缺少管线 ${label}`);
      return p;
    };
    const expectAccum = (label: string, entryPoint: string, depthCompare: string) => {
      const p = byLabel(label);
      const frag = p.desc.fragment as GPUFragmentState;
      expect(frag.entryPoint, label).toBe(entryPoint);
      expect(frag.targets).toHaveLength(2);
      expect(p.desc.depthStencil?.depthCompare, label).toBe(depthCompare);
      expect(p.desc.depthStencil?.depthWriteEnabled, label).toBe(false);
      expect(p.desc.depthStencil?.format, label).toBe('depth32float');
      expect(p.desc.primitive?.cullMode, label).toBe('none');
      expect(p.desc.primitive?.topology, label).toBe('triangle-list');
    };
    expectAccum(LIT_LABELS[0], 'fs_accum', 'less');
    expectAccum(LIT_LABELS[1], 'fs_accum', 'always');
    expectAccum(UNLIT_LABELS[0], TRANSPARENT_UNLIT_ENTRY_POINT, 'less');
    expectAccum(UNLIT_LABELS[1], TRANSPARENT_UNLIT_ENTRY_POINT, 'always');
    // accumulationPipeline 访问器仍是 lit / less 那条（attachPrimitive 用它建绑定组）
    expect(pass.accumulationPipeline).toBe(byLabel(LIT_LABELS[0]));
  });

  it('unlit 两条与 lit 逐项同状态（顶点阶段 / 混合 / 图元 / 深度格式），且四条共用同一个 GPUPipelineLayout 对象', () => {
    const h = makeHarness();
    makePass(h, []);
    const byLabel = (label: string) => h.pipelines.find((x) => x.label === label)!.desc;
    const lit = byLabel(LIT_LABELS[0]), litAlways = byLabel(LIT_LABELS[1]);
    const unlit = byLabel(UNLIT_LABELS[0]), unlitAlways = byLabel(UNLIT_LABELS[1]);
    // 同一个显式 layout 对象（不是各建一份）：图元绑定组对四条管线都有效
    expect(unlit.layout).toBe(lit.layout);
    expect(litAlways.layout).toBe(lit.layout);
    expect(unlitAlways.layout).toBe(lit.layout);
    // device.createPipelineLayout：累积 1 次 + 合成 1 次
    expect(h.layouts).toHaveLength(2);
    const json = (v: unknown) => JSON.stringify(v);
    expect(json(unlit.vertex)).toBe(json(lit.vertex));
    expect(json((unlit.fragment as GPUFragmentState).targets)).toBe(json((lit.fragment as GPUFragmentState).targets));
    expect(json(unlit.primitive)).toBe(json(lit.primitive));
    expect(json(unlit.depthStencil)).toBe(json(lit.depthStencil));
    expect(json(unlitAlways.depthStencil)).toBe(json(litAlways.depthStencil));
    // 与 lit 相比 unlit 只有片段入口与标签两处不同
    const rest = (d: GPURenderPipelineDescriptor) => {
      const { label, fragment, ...others } = d;
      return { label, others: JSON.stringify(others), entry: (fragment as GPUFragmentState).entryPoint };
    };
    const rLit = rest(lit), rUnlit = rest(unlit);
    expect(rUnlit.others).toBe(rLit.others);
    expect(rUnlit.label).not.toBe(rLit.label);
    expect(rUnlit.entry).not.toBe(rLit.entry);
  });
});

// ── ③ execute 路由 ───────────────────────────────────────────────────────────

describe('③ TransparentPass.execute：按 Primitive.unlit / alwaysPassDepth 选累积管线', () => {
  it('unlit 图元走 unlit 管线、lit 图元仍走 lit 管线；alwaysPassDepth 各走 always 变体；每个图元恰好一次 drawIndexed', () => {
    const h = makeHarness();
    const lit = makePrimitive(h.context, false);
    const unlit = makePrimitive(h.context, true);
    const unlitAlways = makePrimitive(h.context, true, true);
    const litAlways = makePrimitive(h.context, false, true);
    // 顺序刻意交错：lit, unlit, unlit+always, lit+always, unlit
    const pass = makePass(h, [lit, unlit, unlitAlways, litAlways, unlit]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView);

    expect(passes).toHaveLength(2); // 累积 + 合成
    expect(passes[0].label).toBe('Transparent Accumulation Pass');
    expect(passes[0].pipelines).toEqual([
      LIT_LABELS[0], UNLIT_LABELS[0], UNLIT_LABELS[1], LIT_LABELS[1], UNLIT_LABELS[0],
    ]);
    expect(passes[0].draws).toEqual([6, 6, 6, 6, 6]);
    // 合成 pass：全屏三角形 1 次 draw(3)，不切图元管线
    expect(passes[1].label).toBe('Transparent Composite Pass');
    expect(passes[1].pipelines).toEqual(['TransparentCompositePipeline']);
    expect(passes[1].draws).toEqual([3]);
  });

  it('相邻同管线图元不重复 setPipeline（lit, lit, unlit, unlit → 2 次）', () => {
    const h = makeHarness();
    const pass = makePass(h, [
      makePrimitive(h.context, false), makePrimitive(h.context, false),
      makePrimitive(h.context, true), makePrimitive(h.context, true),
    ]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView);
    expect(passes[0].pipelines).toEqual([LIT_LABELS[0], UNLIT_LABELS[0]]);
    expect(passes[0].draws).toEqual([6, 6, 6, 6]);
  });

  it('show=false 的半透明图元不画；不透明图元不进透明 pass', () => {
    const h = makeHarness();
    const shown = makePrimitive(h.context, true);
    const hidden = makePrimitive(h.context, true);
    hidden.show = false;
    const opaque = new Primitive(h.context, { vertices: QUAD_VERTICES, indices: QUAD_INDICES, unlit: true });
    const pass = makePass(h, [shown, hidden, opaque]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView);
    expect(passes[0].pipelines).toEqual([UNLIT_LABELS[0]]);
    expect(passes[0].draws).toEqual([6]);
  });

  it('没有任何可见半透明图元时 execute 早退（不编码任何 pass）', () => {
    const h = makeHarness();
    const pass = makePass(h, [makePrimitive(h.context, true)]);
    (pass as unknown as { _primitives: PrimitiveCollection })._primitives.get(0).show = false;
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView);
    expect(passes).toHaveLength(0);
  });
});

// ── ④ 合成通道零重采样 ───────────────────────────────────────────────────────

/** 从合成着色器 vs_main 里解析全屏三角形的三个 NDC 位置与三个 uv。 */
function parseFullscreenTriangle(code: string): { positions: number[][]; uvs: number[][] } {
  const body = bodyOf(code, 'vs_main');
  const block = (name: string): number[][] => {
    const m = new RegExp(`var ${name} = array<vec2<f32>, 3>\\(\\s*vec2<f32>\\(([^)]*)\\),\\s*vec2<f32>\\(([^)]*)\\),\\s*vec2<f32>\\(([^)]*)\\),?\\s*\\);`).exec(body);
    if (!m) throw new Error(`vs_main 里解析不到 var ${name}`);
    return [1, 2, 3].map((i) => m![i]!.split(',').map((v) => Number(v.trim())));
  };
  return { positions: block('positions'), uvs: block('uvs') };
}

function det3(m: number[][]): number {
  return m[0]![0]! * (m[1]![1]! * m[2]![2]! - m[2]![1]! * m[1]![2]!)
    - m[1]![0]! * (m[0]![1]! * m[2]![2]! - m[2]![1]! * m[0]![2]!)
    + m[2]![0]! * (m[0]![1]! * m[1]![2]! - m[1]![1]! * m[0]![2]!);
}

/**
 * 由三个 (pos, uv) 顶点拟合仿射映射 uv = A·pos + B（全屏三角形 w = 1，光栅化插值即线性）。
 * 每个分量 3 个方程 3 个未知数（克莱姆法则）；三点共线时无唯一解 → 抛错。
 */
function fitAffine(positions: number[][], uvs: number[][]) {
  const columns = [positions.map((p) => p[0]!), positions.map((p) => p[1]!), [1, 1, 1]];
  const solve = (rhs: number[]): number[] => {
    const D = det3(columns);
    if (Math.abs(D) < 1e-9) throw new Error('全屏三角形三点共线，仿射拟合无唯一解');
    return [0, 1, 2].map((i) => det3(columns.map((col, j) => (j === i ? rhs : col))) / D);
  };
  const [a, b, c] = solve(uvs.map((u) => u[0]!));
  const [d, e, f] = solve(uvs.map((u) => u[1]!));
  let residual = 0;
  for (let k = 0; k < 3; k++) {
    residual = Math.max(
      residual,
      Math.abs(a! * positions[k]![0]! + b! * positions[k]![1]! + c! - uvs[k]![0]!),
      Math.abs(d! * positions[k]![0]! + e! * positions[k]![1]! + f! - uvs[k]![1]!),
    );
  }
  return { a: a!, b: b!, c: c!, d: d!, e: e!, f: f!, residual };
}

/** 像素中心处 uv·尺寸 与 (x + 0.5, y + 0.5) 的最大偏差（WebGPU 帧缓冲第 0 行在上方 = NDC y = +1）。 */
function worstTexelCenterOffset(fit: ReturnType<typeof fitAffine>, w: number, h: number): number {
  let worst = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const ndcX = (2 * (x + 0.5)) / w - 1;
    const ndcY = 1 - (2 * (y + 0.5)) / h;
    const tu = (fit.a * ndcX + fit.b * ndcY + fit.c) * w;
    const tv = (fit.d * ndcX + fit.e * ndcY + fit.f) * h;
    worst = Math.max(worst, Math.abs(tu - (x + 0.5)), Math.abs(tv - (y + 0.5)));
  }
  return worst;
}

describe('④ 「填充范围内底图发糊」判定：合成通道逐像素线性混合，零重采样', () => {
  it('全屏三角形的 uv 映射：像素中心 uv·尺寸 = (x + 0.5, y + 0.5)，最近邻采样取到的就是自身纹素', () => {
    const { positions, uvs } = parseFullscreenTriangle(stripComments(TRANSPARENT_COMPOSITE_SHADER));
    const fit = fitAffine(positions, uvs);
    expect(fit.residual).toBeLessThan(1e-12);
    // uv.x = (x + 1) / 2、uv.y = (1 − y) / 2
    expect(fit.a).toBeCloseTo(0.5, 12);
    expect(fit.b).toBeCloseTo(0, 12);
    expect(fit.c).toBeCloseTo(0.5, 12);
    expect(fit.d).toBeCloseTo(0, 12);
    expect(fit.e).toBeCloseTo(-0.5, 12);
    expect(fit.f).toBeCloseTo(0.5, 12);
    for (const [w, h] of [[1600, 900], [1280, 720], [1921, 1080], [801, 601]]) {
      expect(worstTexelCenterOffset(fit, w, h), `${w}x${h}`).toBeLessThan(1e-6);
    }
  });

  it('守卫自检：uv 竖直方向写反 / 偏半像素，会被上面两条校验抓到', () => {
    const { positions, uvs } = parseFullscreenTriangle(stripComments(TRANSPARENT_COMPOSITE_SHADER));
    const flipped = fitAffine(positions, uvs.map(([u, v]) => [u, -v]));
    expect(flipped.e).toBeCloseTo(0.5, 12);
    expect(flipped.e).not.toBeCloseTo(-0.5, 6);
    const halfPixel = fitAffine(positions, uvs.map(([u, v]) => [u + 0.5 / 1600, v]));
    expect(Math.abs(halfPixel.c - 0.5)).toBeCloseTo(0.5 / 1600, 12);
    expect(worstTexelCenterOffset(halfPixel, 1600, 900)).toBeCloseTo(0.5, 6);
    expect(() => fitAffine([[0, 0], [1, 1], [2, 2]], uvs)).toThrow('共线');
  });

  it('合成绑定组用最近邻采样器 + 1: 画布尺寸的累积 / 揭示纹理；合成 = src-alpha 混合 (avgColor, 1 − reveal)（逐像素线性混合，无空间滤波）', () => {
    const code = stripComments(TRANSPARENT_COMPOSITE_SHADER);
    expect(code).toContain('let accum  = textureSample(accumTexture,  gSampler, in.uv);');
    expect(code).toContain('let reveal = textureSample(revealTexture, gSampler, in.uv).r;');
    expect(code).toContain('let backgroundVisibility = 1.0 - reveal;');
    expect(code).toContain('let avgColor = accum.rgb / max(accum.a, 1e-5);');
    expect(code).toContain('return vec4<f32>(avgColor, backgroundVisibility);');

    const h = makeHarness(1600, 900);
    makePass(h, [], 'rgba8unorm');
    const composite = h.pipelines.find((p) => p.label === 'TransparentCompositePipeline');
    if (!composite) throw new Error('缺少 TransparentCompositePipeline');
    const firstTarget = (frag: GPUFragmentState) => Array.from(frag.targets as Iterable<GPUColorTargetState | null | undefined>)[0] as GPUColorTargetState;
    const blend = firstTarget(composite.desc.fragment as GPUFragmentState).blend;
    expect(blend?.color).toEqual({ srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    // TransparentPass 自己只建一个采样器（合成用），且是最近邻
    expect(h.samplers).toHaveLength(1);
    expect(h.samplers[0]?.minFilter).toBe('nearest');
    expect(h.samplers[0]?.magFilter).toBe('nearest');
    // 累积 / 揭示纹理 = 画布尺寸（与 G-Buffer 深度同分辨率 → 合成 1:1，无缩放重采样）
    const sizeOf = (label: string) => h.textures.find((t) => t.label === label)?.size;
    expect(sizeOf('Transparent.Accum')).toEqual({ width: 1600, height: 900 });
    expect(sizeOf('Transparent.Reveal')).toEqual({ width: 1600, height: 900 });
  });
});
