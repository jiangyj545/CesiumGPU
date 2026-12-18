import { beforeAll, describe, expect, it } from 'vitest';
import {
  DRAPE_PARAMS_OFFSETS,
  DRAPE_PARAMS_UBO_SIZE,
  DRAPE_SLOT_COUNT,
  DRAPE_TEXTURE_COUNT,
  GBUFFER_SHADER,
  GBUFFER_TERRAIN_ENTRY_POINT,
  GBUFFER_TERRAIN_UNLIT_ENTRY_POINT,
  GLOBE_SURFACE_MARKER,
} from '../../src/shaders/GBufferShader';
import { buildTerrainPipelines, type TerrainPipelines } from '../../src/scene/Primitive';
import { Globe } from '../../src/scene/Globe';
import type { Primitive } from '../../src/scene/Primitive';
import {
  LAYOUT_RULES,
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  layoutStruct,
  reconcileOffsets,
  ruleSensitivity,
  structDef,
} from './wgslUniformLayout';

/**
 * 地形多纹理披覆的着色器 / 管线契约（2026-11-28，设计文档 §5.3）。
 *
 * 背景：挂了地形后每块地形只贴一张「能完整盖住它的最低层」影像（z12 ≈ 33 米/像素），
 * 天地图 L15–L18 的细节用不上。改成每块地形最多叠 16 张更细的影像子瓦片
 * （CesiumJS `u_dayTexture0..15` 的 WebGPU 等价物）：组 2 绑 15 张纹理 + 参数 UBO
 * DrapeParams（槽 0 = 组 1 的 baseColorTexture），片元按地形相对 UV 落在哪个子瓦片格
 * 采哪个槽。两条地形管线：fs_terrain（输出与 fs_globe 完全一致，含地表标记）与
 * fs_terrain_unlit（零法线标记）。
 *
 * node 环境无 WebGPU：静态扫描 WGSL 文本 + 布局计算器 + 记录型假 device。
 */

/** 取 WGSL 文本里 `fn name(` 起到配平的右花括号为止的函数体（入参须已去注释）。 */
function fnBody(blanked: string, name: string): string {
  const start = blanked.indexOf(`fn ${name}(`);
  expect(start, `缺少 fn ${name}`).toBeGreaterThan(-1);
  let depth = 0;
  for (let i = blanked.indexOf('{', start); i < blanked.length; i++) {
    if (blanked[i] === '{') depth++;
    else if (blanked[i] === '}') {
      depth--;
      if (depth === 0) return blanked.slice(start, i + 1);
    }
  }
  throw new Error(`fn ${name} 的花括号不配对`);
}

beforeAll(() => {
  const g = globalThis as unknown as Record<string, unknown>;
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
});

describe('fs_terrain / fs_terrain_unlit：入口与输出约定', () => {
  const blanked = blankWgslComments(GBUFFER_SHADER);

  it('两个地形片段入口存在，导出的入口名常量与之一致', () => {
    expect(GBUFFER_TERRAIN_ENTRY_POINT).toBe('fs_terrain');
    expect(GBUFFER_TERRAIN_UNLIT_ENTRY_POINT).toBe('fs_terrain_unlit');
    expect(blanked).toContain('@fragment\nfn fs_terrain(');
    expect(blanked).toContain('@fragment\nfn fs_terrain_unlit(');
  });

  it('fs_terrain 的三个输出与 fs_globe 完全一致：albedo = 采样色、法线 w = 地表标记、worldPos（含偏置标志位）', () => {
    // 位置纹理 w：本片元实际施加的地表深度偏置量的编码（第③波第 3 轮末版；没偏置 1.0；五个片元
    // 入口同一表达式 gbufGroundBiasW(in.groundBiasDelta)）
    const flagWrite = 'out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));';
    const body = fnBody(blanked, 'fs_terrain');
    expect(body).toContain('out.albedo   = drapeColor(in.uv, du, dv);');
    expect(body).toContain(`out.normal   = vec4<f32>(normalize(in.worldNormal), ${GLOBE_SURFACE_MARKER});`);
    expect(body).toContain(flagWrite);
    // 与 fs_globe 的法线 / worldPos 写法逐字相同（地表光照特例照常生效）
    const globe = fnBody(blanked, 'fs_globe');
    expect(globe).toContain(`out.normal   = vec4<f32>(normalize(in.worldNormal), ${GLOBE_SURFACE_MARKER});`);
    expect(globe).toContain(flagWrite);
  });

  it('fs_terrain_unlit 与 fs_unlit 同约定：零法线 = unlit 标记', () => {
    const flagWrite = 'out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));';
    const body = fnBody(blanked, 'fs_terrain_unlit');
    expect(body).toContain('out.albedo   = drapeColor(in.uv, du, dv);');
    expect(body).toContain('out.normal   = vec4<f32>(vec3<f32>(0.0), 0.0);');
    expect(body).toContain(flagWrite);
    expect(fnBody(blanked, 'fs_unlit')).toContain('out.normal   = vec4<f32>(vec3<f32>(0.0), 0.0);');
    expect(fnBody(blanked, 'fs_unlit')).toContain(flagWrite);
  });

  it('dpdx / dpdy 在两个入口的无条件流里求值；地形函数里没有 textureSample(（隐式导数），槽位采样全是 textureSampleGrad', () => {
    for (const name of ['fs_terrain', 'fs_terrain_unlit']) {
      const body = fnBody(blanked, name);
      const iDpdx = body.indexOf('let du = dpdx(in.uv);');
      const iDpdy = body.indexOf('let dv = dpdy(in.uv);');
      expect(iDpdx).toBeGreaterThan(-1);
      expect(iDpdy).toBeGreaterThan(iDpdx);
      // 入口里没有任何分支（导数必在 uniform control flow 里），也没有 discard
      expect(/\b(if|switch)\s*\(/.test(body)).toBe(false);
      expect(body).not.toContain('discard');
      expect(body).not.toContain('textureSample(');
    }
    // 槽位采样函数：textureSampleGrad 覆盖槽 0..15 共 16 个 case + default 兜底
    const sample = fnBody(blanked, 'drapeSampleSlot');
    expect(sample.match(/textureSampleGrad\(/g)).toHaveLength(DRAPE_SLOT_COUNT + 1);
    expect(sample).not.toContain('textureSample(');
    for (let i = 1; i <= DRAPE_TEXTURE_COUNT; i++) {
      expect(sample).toContain(`textureSampleGrad(drapeTex${i}, baseColorSampler, uv, dx, dy);`);
    }
    expect(sample).toContain('textureSampleGrad(baseColorTexture, baseColorSampler, uv, dx, dy);');
    expect(fnBody(blanked, 'drapeColor')).not.toContain('textureSample(');
  });

  it('子矩形内缩半纹素 + 梯度按槽位缩放；索引钳在网格内；兜底槽不特判', () => {
    expect(blanked).toContain('const DRAPE_HALF_TEXEL: f32 = 0.001953125;');
    expect(DRAPE_SLOT_COUNT).toBeGreaterThan(0);
    const color = fnBody(blanked, 'drapeColor');
    expect(color).toContain('let inset = vec2<f32>(DRAPE_HALF_TEXEL);');
    expect(color).toContain('let loc = clamp((tu - s.xy) / s.z, sub0 + inset, sub1 - inset);');
    expect(color).toContain('return drapeSampleSlot(idx, loc, du * ext / s.z, dv * ext / s.z);');
    expect(color).toContain('let ix = clamp(i32(floor(tu.x)), 0, nx - 1);');
    expect(color).toContain('let iy = clamp(i32(floor(tu.y)), 0, ny - 1);');
    // 梯度来自连续的地形相对 UV（in.uv），不是子矩形 uv
    expect(color).toContain('let tu = drape.rect.xy + uv * ext;');
    // valid 只写进 UBO 供调试回读；着色器不读它（兜底槽采到的就是 1×1 土色）
    expect(color).not.toContain('.w');
  });
});

describe('组 2 绑定与 DrapeParams 布局', () => {
  it('组 2：@binding(0..14) 15 张 texture_2d<f32> + @binding(15) DrapeParams；槽 0 复用组 1 的 baseColorTexture', () => {
    expect(DRAPE_SLOT_COUNT).toBe(16);
    expect(DRAPE_TEXTURE_COUNT).toBe(15);
    expect(DRAPE_SLOT_COUNT).toBe(1 + DRAPE_TEXTURE_COUNT); // 合计 = WebGPU 片元阶段采样纹理默认上限
    const blanked = blankWgslComments(GBUFFER_SHADER);
    for (let i = 0; i < DRAPE_TEXTURE_COUNT; i++) {
      expect(blanked).toContain(`@group(2) @binding(${i}) var drapeTex${i + 1} : texture_2d<f32>;`);
    }
    expect(blanked).toContain('@group(2) @binding(15) var<uniform> drape : DrapeParams;');
    expect(blanked).toContain('@group(1) @binding(1) var baseColorTexture : texture_2d<f32>;');
    // 采样器只有组 1 那一个（组 2 的纹理都沿用 baseColorSampler）
    expect(blanked.match(/: sampler;/g)).toHaveLength(1);
    // fs_main / fs_globe / fs_unlit 原样（隐式导数采样仍在 uniform 流里）
    expect(fnBody(blanked, 'fs_main')).toContain('textureSample(baseColorTexture, baseColorSampler, in.uv)');
    expect(fnBody(blanked, 'fs_globe')).toContain('textureSample(baseColorTexture, baseColorSampler, in.uv)');
  });

  it('DrapeParams 只含 vec4（rect / grid / slots[16]），两种 vec2 对齐规则下偏移相同、288 B，与导出常量对账', () => {
    expect(DRAPE_PARAMS_UBO_SIZE).toBe(288);
    expect(DRAPE_PARAMS_OFFSETS).toEqual({ rect: 0, grid: 16, slots: 32 });
    const defs = collectWgslDefs(blankWgslComments(GBUFFER_SHADER));
    const def = structDef(defs, 'DrapeParams');
    expect(def.members.map((m) => m.name)).toEqual(['rect', 'grid', 'slots']);
    for (const m of def.members) {
      expect(m.typeText === 'vec4<f32>' || m.typeText === 'array<vec4<f32>, 16>', `${m.name}: ${m.typeText}`).toBe(true);
    }
    const sens = ruleSensitivity(def, defs);
    expect(isRuleSensitive(sens)).toBe(false);
    for (const rule of LAYOUT_RULES) {
      const layout = layoutStruct(def, defs, rule);
      expect(layout.offsets, rule).toEqual({ rect: 0, grid: 16, slots: 32 });
      expect(layout.size, rule).toBe(288);
      expect(reconcileOffsets(def, defs, DRAPE_PARAMS_OFFSETS, DRAPE_PARAMS_UBO_SIZE), rule).toEqual([]);
    }
    // slots 数组步长 16 B（uniform 约束）：16 × 16 = 256 B，@32 + 256 = 288
    expect(sens.layouts.current.size).toBe(DRAPE_PARAMS_OFFSETS.slots + DRAPE_SLOT_COUNT * 16);
  });
});

// ── 地形管线：记录型假 device ────────────────────────────────────────────────

/** 记录到的管线描述符里本 spec 关心的字段。 */
interface RecordedPipeline {
  label?: string;
  vertex: { entryPoint: string };
  fragment: { entryPoint: string; targets?: Array<{ format: string }> };
  depthStencil?: { format: string; depthCompare?: string; depthWriteEnabled?: boolean };
  primitive?: { topology: string; cullMode?: string };
}

/** 记录型 device：抓 BGL / pipeline layout / pipeline 描述符；对象带标签便于比对身份。 */
function makeRecordingDevice(): {
  device: GPUDevice;
  bglLayouts: GPUBindGroupLayoutDescriptor[];
  pipelineLayouts: Array<{ bindGroupLayouts: GPUBindGroupLayout[] }>;
  pipelines: RecordedPipeline[];
} {
  const bglLayouts: GPUBindGroupLayoutDescriptor[] = [];
  const pipelineLayouts: Array<{ bindGroupLayouts: GPUBindGroupLayout[] }> = [];
  const pipelines: RecordedPipeline[] = [];
  const device = {
    createShaderModule: () => ({}),
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => { bglLayouts.push(d); return { label: d.label }; },
    createPipelineLayout: (d: { bindGroupLayouts: GPUBindGroupLayout[] }) => { pipelineLayouts.push(d); return { label: 'layout' }; },
    createRenderPipeline: (d: RecordedPipeline) => { pipelines.push(d); return { label: d.label }; },
    createBindGroup: () => ({}),
    createSampler: () => ({}),
  } as unknown as GPUDevice;
  return { device, bglLayouts, pipelineLayouts, pipelines };
}

/** opaque 管线替身：getBindGroupLayout(i) 返回固定身份的对象（WebGPU 按身份比较 BGL）。 */
function fakeOpaquePipeline(): { pipeline: GPURenderPipeline; bgl0: object; bgl1: object } {
  const bgl0 = { label: 'opaque.BGL0' };
  const bgl1 = { label: 'opaque.BGL1' };
  const pipeline = { label: 'Opaque', getBindGroupLayout: (i: number) => (i === 0 ? bgl0 : bgl1) } as unknown as GPURenderPipeline;
  return { pipeline, bgl0, bgl1 };
}

describe('buildTerrainPipelines：两条地形管线，布局三组', () => {
  it('组 2 BGL = 15 张片元纹理 + 1 个 uniform；两条管线布局 [opaque BGL0, opaque BGL1, drapeBGL]，入口 fs_terrain / fs_terrain_unlit', () => {
    const h = makeRecordingDevice();
    const context = { device: h.device } as never;
    const opaque = fakeOpaquePipeline();
    const terrain = buildTerrainPipelines(context, 'depth32float', opaque.pipeline);

    // 前两组按身份复用 opaque 的 BGL；第三组 = 共用的 drape BGL
    expect(h.pipelineLayouts).toHaveLength(2);
    for (const layout of h.pipelineLayouts) {
      expect(layout.bindGroupLayouts).toHaveLength(3);
      expect(layout.bindGroupLayouts[0]).toBe(opaque.bgl0);
      expect(layout.bindGroupLayouts[1]).toBe(opaque.bgl1);
      expect(layout.bindGroupLayouts[2]).toBe(terrain.drapeBindGroupLayout);
    }
    expect(h.bglLayouts).toHaveLength(1);
    const drapeBgl = h.bglLayouts[0];
    const entries = [...drapeBgl.entries];
    expect(entries).toHaveLength(16);
    for (let i = 0; i < DRAPE_TEXTURE_COUNT; i++) {
      expect(entries[i].binding).toBe(i);
      expect(entries[i].visibility).toBe(GPUShaderStage.FRAGMENT);
      expect('texture' in entries[i]).toBe(true);
    }
    expect(entries[15]).toEqual({ binding: 15, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } });

    // 片段入口与 G-Buffer 目标（与 globe 管线同款）
    expect(h.pipelines.map((p) => p.fragment.entryPoint)).toEqual([
      GBUFFER_TERRAIN_ENTRY_POINT, GBUFFER_TERRAIN_UNLIT_ENTRY_POINT,
    ]);
    for (const p of h.pipelines) {
      expect(p.vertex.entryPoint).toBe('vs_main');
      // PBR 改造（2026-12-18）：G-Buffer 增 material / emissive 两张 rgba8unorm；
      // 旧地形管线对这两张只清空不写入（writeMask: 0），前三个目标格式不变
      const targets = p.fragment.targets ?? [];
      expect(targets.map((t) => t.format)).toEqual([
        'rgba8unorm', 'rgba16float', 'rgba32float', 'rgba8unorm', 'rgba8unorm',
      ]);
      expect((targets[3]?.writeMask ?? 0xF) as number).toBe(0);
      expect((targets[4]?.writeMask ?? 0xF) as number).toBe(0);
      expect(p.depthStencil?.format).toBe('depth32float');
      expect(p.depthStencil?.depthCompare).toBe('less');
      expect(p.depthStencil?.depthWriteEnabled).toBe(true);
      expect(p.primitive?.topology).toBe('triangle-list');
    }
    expect(terrain.lit).not.toBe(terrain.unlit);
  });
});

// ── Globe.drawTiles：地形段切管线、逐块绑组 2、画完恢复 ─────────────────────

/** 记录 pass 调用序列的替身。 */
function recordingPass(): { calls: string[]; pass: GPURenderPassEncoder } {
  const calls: string[] = [];
  const pass = {
    setPipeline: (p: { label?: string }) => { calls.push(`pipeline:${p.label}`); },
    setBindGroup: (index: number, bg: { label?: string }) => { calls.push(`bind:${index}:${bg.label}`); },
    drawIndexed: (n: number) => { calls.push(`draw:${n}`); },
  } as unknown as GPURenderPassEncoder;
  return { calls, pass };
}

/** 把带 / 不带 drape 记录的地形条目塞进私有 Map（仓库先例：globePickSet.spec.ts）。 */
function injectTerrain(globe: Globe, parts: Array<{ key: string; drape?: string }>): void {
  const g = globe as unknown as { _terrainPrimitives: Map<string, unknown> };
  for (const { key, drape } of parts) {
    const primitive = {
      drawOpaque(pass: GPURenderPassEncoder) { pass.drawIndexed(1); },
    } as unknown as Primitive;
    g._terrainPrimitives.set(key, drape === undefined
      ? { primitive, texture: {} }
      : { primitive, texture: {}, drape: { bindGroup: { label: drape } } });
  }
}

describe('Globe.drawTiles：多纹理地形条目走地形管线', () => {
  const terrainPipelines = {
    lit: { label: 'terrain-lit' },
    unlit: { label: 'terrain-unlit' },
    drapeBindGroupLayout: { label: 'drape-bgl' },
  } as unknown as TerrainPipelines;
  const surface = { label: 'surface' } as GPURenderPipeline;

  it('给出 surfacePipeline 时：地形段 setPipeline(地形管线) + 每块 setBindGroup(2)，画完恢复 surfacePipeline', () => {
    const globe = new Globe({ device: {} } as never);
    globe.setTerrainPipelines(terrainPipelines);
    injectTerrain(globe, [{ key: '5/25/12', drape: 'bg-a' }, { key: '5/26/12', drape: 'bg-b' }]);
    const { calls, pass } = recordingPass();
    globe.drawTiles(pass, {} as GPUBindGroup, surface);
    expect(calls).toEqual([
      'pipeline:terrain-lit', 'bind:2:bg-a', 'draw:1', 'bind:2:bg-b', 'draw:1', 'pipeline:surface',
    ]);
  });

  it('enableLighting = false → 走 unlit 变体；无 drape 的条目（geographic / 未接入）前先恢复调用方管线', () => {
    const globe = new Globe({ device: {} } as never);
    globe.setTerrainPipelines(terrainPipelines);
    globe.enableLighting = false;
    // 地形绘制顺序 = tile key 字典序，与注入顺序无关（P2-22，见 globeTerrainDrawOrder.spec.ts）。
    // 这里故意倒序注入：按字典序 5/25/12 < 5/25/20 < 5/26/12，无 drape 的那块恰好排在两块带 drape 的中间。
    injectTerrain(globe, [{ key: '5/26/12', drape: 'bg-b' }, { key: '5/25/20' }, { key: '5/25/12', drape: 'bg-a' }]);
    const { calls, pass } = recordingPass();
    globe.drawTiles(pass, {} as GPUBindGroup, surface);
    expect(calls).toEqual([
      'pipeline:terrain-unlit', 'bind:2:bg-a', 'draw:1',
      'pipeline:surface', 'draw:1',
      'pipeline:terrain-unlit', 'bind:2:bg-b', 'draw:1',
      'pipeline:surface',
    ]);
  });

  it('不给 surfacePipeline（拾取等调用方）或未接入地形管线 → 不切管线、不绑组 2', () => {
    const globe = new Globe({ device: {} } as never);
    globe.setTerrainPipelines(terrainPipelines);
    injectTerrain(globe, [{ key: '5/25/12', drape: 'bg-a' }]);
    const noSurface = recordingPass();
    globe.drawTiles(noSurface.pass, {} as GPUBindGroup);
    expect(noSurface.calls).toEqual(['draw:1']);

    const bare = new Globe({ device: {} } as never); // 未 setTerrainPipelines
    injectTerrain(bare, [{ key: '5/25/12', drape: 'bg-a' }]);
    const bareRec = recordingPass();
    bare.drawTiles(bareRec.pass, {} as GPUBindGroup, surface);
    expect(bareRec.calls).toEqual(['draw:1']);
  });

  it('拾取快照 tilePrimitives 仍含全部地形图元（拾取走组 1，不受多纹理影响）', () => {
    const globe = new Globe({ device: {} } as never);
    globe.setTerrainPipelines(terrainPipelines);
    injectTerrain(globe, [{ key: '5/25/12', drape: 'bg-a' }, { key: '5/26/12', drape: 'bg-b' }]);
    expect(globe.tilePrimitives).toHaveLength(2);
  });
});
