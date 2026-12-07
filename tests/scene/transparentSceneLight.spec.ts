/**
 * transparentSceneLight.spec.ts – lit 半透明图元跟随场景首盏方向光（2026-12-07）
 *
 * 现象：TransparentShader 的 lit 累积入口 fs_accum（以及 2026-12-07 新增的压顶入口 fs_blend）对普通
 * 网格乘 Lambert 项时，光向 L 是写死在 ECEF 世界系里的常量 normalize(0.5, 1.0, 0.3)，与场景太阳
 * 无关——同一模型在地球不同位置明暗差 5 倍；页面用 CelestialClock 调太阳时间（scene.lights[0].direction）
 * 时，不透明物跟着变、半透明部分不跟着变（48 / 75 / 90 / 93 / 131 页都设太阳）。
 *
 * 修复：TransparentShader 增加第 3 组 UBO `SceneLightUniforms`（vec4：xyz = 场景首盏方向光的传播方向，
 * w = 提供标志）与 `transparentLightDir()`（L = −传播方向；w ≤ 0.5 / 退化向量回退固定光向）；TransparentPass
 * 建这块 UBO + BGL + 绑定组，八条管线的 layout 都是 [camera, model, sceneLight]，两个绘制子段各设一次
 * `setBindGroup(2)`；Scene.render 每帧用 `lights[0].direction` 调 setLightDirection（与 LightingPass 同源）。
 * 图元的绑定组只占 0 / 1 组，不受影响。
 *
 * 本 spec 钉住：① 着色器（声明 / 光向函数 / 两个 lit 入口都改读、unlit 入口不读）② 数值参考（武汉地表
 * 在缺省光 / 固定光向下的 Lambert 系数，回退路径与旧值逐位相同）③ TransparentPass 的 UBO / layout /
 * setBindGroup / 同值早退 ④ Scene 接线（静态守卫）。
 */
import fs from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import { TransparentPass } from '../../src/scene/passes/TransparentPass';
import {
  TRANSPARENT_ACCUMULATION_ENTRY_POINT,
  TRANSPARENT_ACCUMULATION_SHADER,
  TRANSPARENT_BLEND_ENTRY_POINT,
  TRANSPARENT_BLEND_UNLIT_ENTRY_POINT,
  TRANSPARENT_COMPOSITE_SHADER,
  TRANSPARENT_UNLIT_ENTRY_POINT,
} from '../../src/shaders/TransparentShader';
import { Primitive, PrimitiveCollection } from '../../src/scene/Primitive';
import { ecefFromLonLatHeight } from '../../src/terrain/TerrainProvider';
import type { Context } from '../../src/renderer/Context';

vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUColorWrite', { RED: 4 });
vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2 });

// ── 工具 ─────────────────────────────────────────────────────────────────────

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

const normalize = (v: readonly number[]): [number, number, number] => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
};
const dot = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** 着色器 transparentLightDir() 的 CPU 镜像：w ≤ 0.5 或退化向量 → 固定光向；否则 −传播方向。 */
function transparentLightDir(ubo: readonly number[]): [number, number, number] {
  const d = ubo.slice(0, 3);
  if (ubo[3] > 0.5 && dot(d, d) > 1e-12) return normalize([-d[0], -d[1], -d[2]]);
  return normalize([0.5, 1.0, 0.3]);
}

/** fs_accum / fs_blend 的明暗系数：max(dot(N, L), 0)·0.8 + 0.2。 */
function lambertFactor(L: readonly number[], N: readonly number[]): number {
  return Math.max(dot(N, L), 0) * 0.8 + 0.2;
}

/** 归一化 ECEF 位置处的径向单位向量（= 贴地图元的法线）。 */
function radialNormal(lonDeg: number, latDeg: number): [number, number, number] {
  const p: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(lonDeg, latDeg, 6, p);
  return normalize(p);
}

const DEFAULT_LIGHT_DIR: [number, number, number] = [0.5, -0.3, -0.8]; // Scene 构造里的缺省太阳光（DirectionalLight.direction）
const WUHAN = { lon: 114.31, lat: 30.496 } as const;                   // 115 页分析区

// ── 记录型假 device / 编码器 ─────────────────────────────────────────────────

interface Harness {
  context: Context;
  pipelines: { label: string; desc: GPURenderPipelineDescriptor }[];
  layouts: GPUPipelineLayoutDescriptor[];
  bgls: string[];
  bindGroups: GPUBindGroupDescriptor[];
  writes: { buffer: { label: string }; data: Float32Array }[];
  destroyed: string[];
}

function makeHarness(): Harness {
  const h: Harness = { context: null as unknown as Context, pipelines: [], layouts: [], bgls: [], bindGroups: [], writes: [], destroyed: [] };
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', size: d.size, destroy: () => { h.destroyed.push(d.label ?? ''); } }),
    createSampler: () => ({}),
    createTexture: (d: GPUTextureDescriptor) => ({ label: d.label, createView: () => ({ texture: d.label }), destroy: () => undefined }),
    createShaderModule: (d: GPUShaderModuleDescriptor) => ({ code: d.code }),
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => { h.bgls.push(d.label ?? ''); return { bgl: d.label }; },
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => { h.layouts.push(d); return { layout: true, d }; },
    createBindGroup: (d: GPUBindGroupDescriptor) => { h.bindGroups.push(d); return { bindGroup: true, d }; },
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      const p = { label: d.label ?? '', desc: d, getBindGroupLayout: () => ({}) };
      h.pipelines.push(p);
      return p;
    },
    queue: { writeTexture: () => undefined },
  } as unknown as GPUDevice;
  h.context = {
    device, drawingBufferWidth: 1600, drawingBufferHeight: 900,
    writeBuffer: (buffer: { label: string }, _offset: number, data: Float32Array) => { h.writes.push({ buffer, data: new Float32Array(data) }); },
    createSampler: () => ({}),
  } as unknown as Context;
  return h;
}

interface PassRecord { label: string; bindGroups: number[]; pipelines: string[] }

function makeEncoder(): { encoder: GPUCommandEncoder; passes: PassRecord[] } {
  const passes: PassRecord[] = [];
  let current: PassRecord | null = null;
  const pass = {
    setPipeline: (p: { label?: string }) => { current!.pipelines.push(p.label ?? ''); },
    setBindGroup: (index: number) => { current!.bindGroups.push(index); },
    setVertexBuffer: () => undefined,
    setIndexBuffer: () => undefined,
    drawIndexed: () => undefined,
    draw: () => undefined,
    end: () => { current = null; },
  };
  const encoder = {
    beginRenderPass: (d: GPURenderPassDescriptor) => {
      current = { label: d.label ?? '', bindGroups: [], pipelines: [] };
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

function makePass(h: Harness, prims: Primitive[]): TransparentPass {
  const collection = new PrimitiveCollection();
  const pass = new TransparentPass(h.context, { getDepthView: () => ({ depth: true }) } as never, collection, 1600, 900, 'rgba16float');
  pass.prepare();
  for (const p of prims) {
    p.buildTransparentBindGroups(pass.accumulationPipeline!, {} as GPUBuffer, {} as GPUBindGroupLayout);
    collection.add(p);
  }
  return pass;
}

const litPrim = (h: Harness, opts: { unlit?: boolean; blendOnTop?: boolean } = {}) => {
  const prim = new Primitive(h.context, { vertices: QUAD_VERTICES, indices: QUAD_INDICES, translucent: true, unlit: opts.unlit ?? false, blendOnTop: opts.blendOnTop });
  return prim;
};

const lightWrites = (h: Harness) => h.writes.filter((w) => w.buffer.label === 'TransparentPass.SceneLightUBO').map((w) => Array.from(w.data));
/** UBO 是 Float32Array：按 f32 精度比较（-0.3 落盘成 -0.30000001192092896）。 */
const expectWrite = (actual: number[], expected: number[]) => {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) expect(actual[i]).toBeCloseTo(expected[i], 6);
};

// ── ① 着色器 ─────────────────────────────────────────────────────────────────

describe('① TransparentShader：lit 半透明图元的光向改读场景首盏方向光（第 3 组 UBO）', () => {
  it('SceneLightUniforms 与 @group(2) @binding(0) 各声明一次；transparentLightDir 取反传播方向、未提供回退固定光向', () => {
    const code = stripComments(TRANSPARENT_ACCUMULATION_SHADER);
    expect(code.match(/struct SceneLightUniforms \{/g)).toHaveLength(1);
    expect(code).toContain('direction : vec4<f32>,');
    expect(code.match(/@group\(2\) @binding\(0\) var<uniform> sceneLight : SceneLightUniforms;/g)).toHaveLength(1);
    // 第 0 / 1 组的声明不受影响（相机 / 模型 / 材质）
    expect(code).toContain('@group(0) @binding(0) var<uniform> camera   : CameraUniforms;');
    expect(code).toContain('@group(1) @binding(0) var<uniform> model    : ModelUniforms;');
    expect(code).toContain('@group(1) @binding(1) var<uniform> material : MaterialUniforms;');
    const helper = functionSource(code, 'transparentLightDir');
    expect(helper).toContain('let d = sceneLight.direction.xyz;');
    expect(helper).toContain('if (sceneLight.direction.w > 0.5 && dot(d, d) > 1e-12) {');
    expect(helper).toContain('return normalize(-d);');
    expect(helper).toContain('return normalize(vec3<f32>(0.5, 1.0, 0.3));');
  });

  it('fs_accum 与 fs_blend（两个 lit 入口）都用 transparentLightDir()，不再出现写死的光向', () => {
    const code = stripComments(TRANSPARENT_ACCUMULATION_SHADER);
    for (const name of [TRANSPARENT_ACCUMULATION_ENTRY_POINT, TRANSPARENT_BLEND_ENTRY_POINT]) {
      const body = bodyOf(code, name);
      expect(body, name).toContain('let L       = transparentLightDir();');
      expect(body, name).not.toContain('vec3<f32>(0.5, 1.0, 0.3)');
      expect(body, name).toContain('let NdotL   = max(dot(normalize(in.worldNormal), L), 0.0) * 0.8 + 0.2;');
    }
    // 整个着色器里固定光向只剩回退分支里的一处
    expect(code.match(/vec3<f32>\(0\.5, 1\.0, 0\.3\)/g)).toHaveLength(1);
  });

  it('unlit 入口（fs_accum_unlit / fs_blend_unlit）不读场景光——原色输出契约不变', () => {
    const code = stripComments(TRANSPARENT_ACCUMULATION_SHADER);
    for (const name of [TRANSPARENT_UNLIT_ENTRY_POINT, TRANSPARENT_BLEND_UNLIT_ENTRY_POINT]) {
      expect(bodyOf(code, name), name).not.toContain('sceneLight');
      expect(bodyOf(code, name), name).not.toContain('transparentLightDir');
    }
    // 合成着色器是独立模块，仍只用它自己的第 0 组
    expect(TRANSPARENT_COMPOSITE_SHADER).not.toContain('group(2)');
  });

  it('守卫自检：把 lit 入口的光向改回常量 / 删掉回退分支 / 取反写错，都会被抓', () => {
    const check = (wgsl: string): string[] => {
      const problems: string[] = [];
      const c = stripComments(wgsl);
      for (const name of [TRANSPARENT_ACCUMULATION_ENTRY_POINT, TRANSPARENT_BLEND_ENTRY_POINT]) {
        const b = bodyOf(c, name);
        if (!b.includes('let L       = transparentLightDir();')) problems.push(`${name} 没读 transparentLightDir`);
      }
      const helper = functionSource(c, 'transparentLightDir');
      if (!helper.includes('sceneLight.direction.w > 0.5')) problems.push('回退分支缺失');
      if (!helper.includes('return normalize(-d);')) problems.push('传播方向没取反');
      return problems;
    };
    const code = TRANSPARENT_ACCUMULATION_SHADER;
    expect(check(code)).toEqual([]);
    expect(check(code.replace('let L       = transparentLightDir();   // 场景首盏方向光（2026-12-07 起不再是写死的固定光向）', 'let L       = normalize(vec3<f32>(0.5, 1.0, 0.3));')))
      .toEqual(expect.arrayContaining([`${TRANSPARENT_ACCUMULATION_ENTRY_POINT} 没读 transparentLightDir`]));
    expect(check(code.replace('if (sceneLight.direction.w > 0.5 && dot(d, d) > 1e-12) {', 'if (dot(d, d) > 1e-12) {'))).toContain('回退分支缺失');
    expect(check(code.replace('return normalize(-d);', 'return normalize(d);'))).toContain('传播方向没取反');
  });
});

// ── ② 数值参考 ───────────────────────────────────────────────────────────────

describe('② 数值参考：武汉地表在缺省光 / 固定光向下的 Lambert 系数；回退路径与旧值逐位相同', () => {
  it('未提供场景光（w = 0 / 退化向量）→ 固定光向，系数 0.7255（与 2026-12-06 unlit 修复时的基线一致）', () => {
    const N = radialNormal(WUHAN.lon, WUHAN.lat);
    const fixed = normalize([0.5, 1.0, 0.3]);
    const kFixed = lambertFactor(fixed, N);
    expect(kFixed).toBeCloseTo(0.7255, 3);
    expect(transparentLightDir([0, 0, 0, 0])).toEqual(fixed);
    expect(transparentLightDir([0.5, -0.3, -0.8, 0])).toEqual(fixed);          // w ≤ 0.5：有向量也不算
    expect(transparentLightDir([0, 0, 0, 1])).toEqual(fixed);                   // 退化向量
    expect(lambertFactor(transparentLightDir([0, 0, 0, 0]), N)).toBeCloseTo(kFixed, 12);
  });

  it('场景缺省太阳光 [0.5, -0.3, -0.8] → L = normalize(-d)，系数 0.866（不再是被写死光向的 0.7255）', () => {
    const N = radialNormal(WUHAN.lon, WUHAN.lat);
    const L = transparentLightDir([DEFAULT_LIGHT_DIR[0], DEFAULT_LIGHT_DIR[1], DEFAULT_LIGHT_DIR[2], 1]);
    expect(L).toEqual(normalize([-0.5, 0.3, 0.8]));
    expect(Math.hypot(...L)).toBeCloseTo(1, 12);
    const kDefault = lambertFactor(L, N);
    expect(kDefault).toBeCloseTo(0.8607, 4);
    expect(kDefault).toBeGreaterThan(lambertFactor(normalize([0.5, 1.0, 0.3]), N));
  });

  it('页面调太阳（scene.lights[0].direction 变）→ 系数跟着变：背光面落到下限 0.2，向光面最高 1.0', () => {
    const N = radialNormal(WUHAN.lon, WUHAN.lat);
    // 光从地表另一侧照来（传播方向 = 径向，即光源在地底）→ N·L < 0 → 下限
    const away = transparentLightDir([N[0], N[1], N[2], 1]);
    expect(lambertFactor(away, N)).toBeCloseTo(0.2, 12);
    // 光从天顶照来（传播方向 = −径向，光源在正上方）→ N·L = 1 → 1.0
    const zenith = transparentLightDir([-N[0], -N[1], -N[2], 1]);
    expect(lambertFactor(zenith, N)).toBeCloseTo(1.0, 12);
    // 固定光向不随 direction 变：同一个 w=0 的 UBO 两次结果相同
    expect(transparentLightDir([0.3, 0.4, 0.5, 0])).toEqual(transparentLightDir([-0.9, 0.1, 0.2, 0]));
  });
});

// ── ③ TransparentPass ────────────────────────────────────────────────────────

describe('③ TransparentPass：场景光 UBO / 第 3 组 layout / 子段 setBindGroup(2) / 同值早退', () => {
  it('prepare() 后八条管线的 layout 都是 [camera, model, sceneLight] 同一个对象；场景光 BGL / 绑定组各建一次', () => {
    const h = makeHarness();
    const pass = makePass(h, []);
    expect(h.bgls).toContain('Transparent.BGL2');
    expect(h.bgls.filter((l) => l === 'Transparent.BGL2')).toHaveLength(1);
    expect(h.pipelines).toHaveLength(9); // 累积 4 + 压顶 4 + 合成 1
    const lit = h.pipelines.find((p) => p.label === 'TransparentAccumPipeline')!.desc;
    for (const p of h.pipelines) {
      if (p.label === 'TransparentCompositePipeline') continue;
      expect(p.desc.layout, p.label).toBe(lit.layout);
    }
    expect(h.layouts[0].bindGroupLayouts).toHaveLength(3);
    expect(h.layouts[0].bindGroupLayouts![2]).toBeDefined(); // 第 3 组存在
    expect(h.layouts).toHaveLength(2); // 累积/压顶共用 1 个 + 合成 1 个（场景光不多建 pipeline layout）
    const bg = h.bindGroups.find((b) => b.label === 'Transparent.SceneLightBG');
    expect(bg).toBeDefined();
    expect(bg!.entries).toHaveLength(1);
    expect((bg!.entries[0].resource as GPUBufferBinding).buffer).toBe(pass.sceneLightUniformBuffer);
    // UBO = SceneLightUniforms（vec4）= 16 字节（小于它绑定组校验会失败；变异 size 16→8 必须被抓）
    expect(pass.sceneLightUniformBuffer.size).toBe(16);
  });

  it('setLightDirection：写 [x, y, z, 1]；同值不重写；null / 非有限 → [0, 0, 0, 0]（着色器回退固定光向）', () => {
    const h = makeHarness();
    const pass = makePass(h, []);
    expect(lightWrites(h)).toEqual([]); // 构造 / prepare 不写
    pass.setLightDirection(DEFAULT_LIGHT_DIR);
    expect(lightWrites(h).length).toBe(1);
    expectWrite(lightWrites(h)[0], [0.5, -0.3, -0.8, 1]);
    pass.setLightDirection(DEFAULT_LIGHT_DIR);
    pass.setLightDirection([0.5, -0.3, -0.8]);
    expect(lightWrites(h)).toHaveLength(1); // 同值早退
    pass.setLightDirection([1, 0, 0]);
    expect(lightWrites(h)).toHaveLength(2);
    expectWrite(lightWrites(h)[1], [1, 0, 0, 1]);
    pass.setLightDirection(null);
    expectWrite(lightWrites(h)[2], [0, 0, 0, 0]);
    pass.setLightDirection(null);
    expect(lightWrites(h)).toHaveLength(3); // 已是未提供，不重写
    pass.setLightDirection([Number.NaN, 0, 0]);
    expect(lightWrites(h)).toHaveLength(3);
    pass.setLightDirection([0, 0, 0]);
    expectWrite(lightWrites(h)[3], [0, 0, 0, 1]); // 零向量照写（着色器按退化向量回退）
  });

  it('execute：累积段与压顶段各设一次 setBindGroup(2)，合成段不设；图元自己的 0 / 1 组绑定组照旧', () => {
    const h = makeHarness();
    const pass = makePass(h, [litPrim(h), litPrim(h, { blendOnTop: true })]);
    const { encoder, passes } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView);
    expect(passes.map((p) => p.label)).toEqual(['Transparent Accumulation Pass', 'Transparent Composite Pass', 'Transparent Blend-On-Top Pass']);
    for (const p of [passes[0], passes[2]]) {
      expect(p.bindGroups.filter((i) => i === 2), p.label).toHaveLength(1);
      expect(p.bindGroups[0], p.label).toBe(2); // 设在第一个图元之前
    }
    expect(passes[1].bindGroups).toEqual([0]); // 合成段只设它自己的第 0 组，不设场景光
  });

  it('destroy() 销毁场景光 UBO', () => {
    const h = makeHarness();
    const pass = makePass(h, []);
    pass.destroy();
    expect(h.destroyed).toContain('TransparentPass.SceneLightUBO');
    expect(h.destroyed).toContain('TransparentPass.CameraUBO');
  });
});

// ── ④ Scene 接线（静态守卫）──────────────────────────────────────────────────

describe('④ Scene.render 每帧把 lights[0].direction 下发给 TransparentPass（与 LightingPass 同源）', () => {
  it('Scene.ts 在 updateLights 之后调用 _transparentPass.setLightDirection(lights[0]?.direction ?? null)', () => {
    const src = fs.readFileSync(new URL('../../src/scene/Scene.ts', import.meta.url), 'utf8');
    const call = 'this._transparentPass?.setLightDirection(this.lights[0]?.direction ?? null);';
    expect(src).toContain(call);
    const iUpdate = src.indexOf('this._lightingPass.updateLights(this.lights);');
    const iCall = src.indexOf(call);
    expect(iUpdate).toBeGreaterThan(0);
    expect(iCall).toBeGreaterThan(iUpdate);
    expect(iCall - iUpdate).toBeLessThan(400); // 紧挨着，不是别处的另一份调用
    expect(src.match(/setLightDirection\(/g)).toHaveLength(1);
  });
});
