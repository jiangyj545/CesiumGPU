import { beforeAll, describe, expect, it } from 'vitest';
import { join } from 'node:path';
import { CompositePass, type CompositeFrameParams } from '../../src/postprocessing/passes/CompositePass';
import { DownsamplePass } from '../../src/postprocessing/passes/DownsamplePass';
import { UpsamplePass } from '../../src/postprocessing/passes/UpsamplePass';
import { OverlayPass } from '../../src/scene/passes/OverlayPass';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Camera } from '../../src/scene/Camera';
import type { Context } from '../../src/renderer/Context';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import {
  BLUR_PARAMS_OFFSETS,
  BLUR_PARAMS_UBO_SIZE,
  BLUR_SHADER,
} from '../../src/shaders/postprocess/BlurShader';
import {
  COMPOSITE_PARAMS_OFFSETS,
  COMPOSITE_PARAMS_UBO_SIZE,
  COMPOSITE_SHADER,
} from '../../src/shaders/postprocess/CompositeShader';
import {
  UPSAMPLE_PARAMS_OFFSETS,
  UPSAMPLE_PARAMS_UBO_SIZE,
  UPSAMPLE_SHADER,
} from '../../src/shaders/postprocess/UpsampleShader';
import {
  OVERLAY_CAMERA_OFFSETS,
  OVERLAY_CAMERA_UBO_SIZE,
  OVERLAY_SHADER,
} from '../../src/shaders/OverlayShader';
import {
  TAA_PARAMS_OFFSETS,
  TAA_PARAMS_UBO_SIZE,
  TAA_SHADER,
} from '../../src/shaders/TAAShader';
import {
  LAYOUT_RULES,
  RULE_LABEL,
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  layoutStruct,
  reconcileOffsets,
  ruleSensitivity,
  scanUniformBindings,
  sensitivitySummary,
  structDef,
  wgslTypeInfo,
  type StructLayout,
  type UniformScan,
} from './wgslUniformLayout';

/**
 * WGSL uniform 布局全仓守卫（2026-11-25）。
 *
 * 背景：uniform 地址空间里 `vec2<f32>` 的对齐随浏览器版本漂移（本机 Chrome
 * 157.0.8103.80 起 8 B，现行规范；旧版 Chrome 16 B）。2026-11-24 只修了读 RTC
 * 尾段的两份相机 UBO；2026-11-25 把余下 11 份裸 `nearFar` 一并钉住，并把唯一
 * 真正「只在一种规则下对」的 `CompositeParams`（sunUv: vec2 后跟 7 个 f32，CPU 按
 * 自然对齐写——Chrome 157 对、旧版 Chrome 上 sunUv 读到 ghosts / time）改成
 * vec4。本 spec 三件事：
 *   1. 计算器自检：拿 WGSL 规范 CRD §14.4.1 / §14.4.2 / §14.4.5 的示例逐项对数，
 *      并钉住「解析失败抛错、不静默跳过」；
 *   2. 全仓通扫：src/ 下每一处 `var<uniform>` 绑定的 struct，两种规则下逐成员
 *      同偏移、同大小——不允许任何「规则敏感」成员；
 *   3. 后处理 Params / OverlayCamera：CPU 导出的偏移常量 ↔ 计算器（两种规则）
 *      ↔ pass 实际写入三方对账，struct 大小 ≤ 导出的 buffer 大小。
 */

const SRC_ROOT = join(__dirname, '../../src');

let scanCache: UniformScan | null = null;

/** 全仓通扫（本文件内只跑一次；解析 / 覆盖对账失败即抛，由用例报出）。 */
function scan(): UniformScan {
  if (!scanCache) scanCache = scanUniformBindings(SRC_ROOT);
  return scanCache;
}

/** 布局计算：去注释 → 收集 struct → 按 `current` 规则求 `S` 的布局。 */
function layoutOf(wgsl: string, name = 'S', rule: 'current' | 'legacy' = 'current'): StructLayout {
  const defs = collectWgslDefs(blankWgslComments(wgsl));
  return layoutStruct(structDef(defs, name), defs, rule);
}

/** 这段 WGSL 里以 `varName.成员` 形式读取过的 `typeName` 成员（去重）。 */
function readMembers(wgsl: string, typeName: string): string[] {
  const blanked = blankWgslComments(wgsl);
  const varName = new RegExp(`var<uniform>\\s+(\\w+)\\s*:\\s*${typeName}\\s*;`).exec(blanked)?.[1];
  if (!varName) throw new Error(`${typeName} 没有对应的 var<uniform> 绑定`);
  return [...new Set([...blanked.matchAll(new RegExp(`\\b${varName}\\.(\\w+)`, 'g'))].map((m) => m[1]))];
}

// ── node 环境无 WebGPU 全局枚举：桩范式照 tests/postprocess/godRays.spec.ts ────
beforeAll(() => {
  const g = globalThis as unknown as Record<string, unknown>;
  g.GPUBufferUsage ??= {
    MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32,
    UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512,
  };
  g.GPUTextureUsage ??= {
    COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16,
  };
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
});

interface RecordedWrite { label: string | undefined; f32: Float32Array }

/** 记录型桩 device：抓 createBuffer 的大小与 writeBuffer 的载荷。 */
function makeRecordingDevice(): {
  device: GPUDevice;
  buffers: { label: string | undefined; size: number }[];
  writes: RecordedWrite[];
} {
  const buffers: { label: string | undefined; size: number }[] = [];
  const writes: RecordedWrite[] = [];
  const record = (buffer: { label?: string }, data: ArrayBufferView): void => {
    const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
    writes.push({ label: buffer.label, f32: new Float32Array(bytes) });
  };
  const device = {
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createBindGroup: () => ({}),
    createSampler: () => ({}),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    createBuffer: (d: GPUBufferDescriptor) => {
      buffers.push({ label: d.label, size: d.size });
      return { label: d.label, size: d.size, destroy: () => undefined };
    },
    queue: {
      writeBuffer: (buffer: { label?: string }, _offset: number, data: ArrayBufferView) => record(buffer, data),
      writeTexture: () => undefined,
    },
  } as unknown as GPUDevice;
  return { device, buffers, writes };
}

function makeStubEncoder(): GPUCommandEncoder {
  const pass = { setPipeline: () => undefined, setBindGroup: () => undefined, draw: () => undefined, end: () => undefined };
  return { beginRenderPass: () => pass } as unknown as GPUCommandEncoder;
}

// ── 1. 计算器自检 ──────────────────────────────────────────────────────────────

describe('WGSL uniform 布局计算器（WGSL CRD §14.4.1 / §14.4.2 / §14.4.5 示例逐项对数）', () => {
  it('标量 / 向量 / 矩阵的 AlignOf 与 SizeOf（§14.4.1 表；vec3 对齐 16、大小 12；含 vec2f / mat4x4f 这类别名）', () => {
    const defs = collectWgslDefs('');
    const table: ReadonlyArray<readonly [type: string, align: number, size: number]> = [
      // 标量
      ['f32', 4, 4], ['i32', 4, 4], ['u32', 4, 4], ['f16', 2, 2], ['bool', 4, 4],
      // 向量：AlignOf = 分量数 × 分量宽（3 / 4 分量按 4 分量宽），SizeOf = 分量数 × 分量宽
      ['vec2<f32>', 8, 8], ['vec3<f32>', 16, 12], ['vec4<f32>', 16, 16],
      ['vec2<i32>', 8, 8], ['vec3<u32>', 16, 12], ['vec2<bool>', 8, 8], ['vec3<bool>', 16, 12],
      ['vec2<f16>', 4, 4], ['vec3<f16>', 8, 6], ['vec4<f16>', 8, 8],
      // 预定义别名
      ['vec2f', 8, 8], ['vec3f', 16, 12], ['vec4f', 16, 16], ['vec2h', 4, 4], ['vec3h', 8, 6],
      ['vec2i', 8, 8], ['vec3u', 16, 12], ['vec4u', 16, 16],
      // 矩阵：AlignOf = AlignOf(列向量)，SizeOf = 列数 × AlignOf(列向量)
      ['mat2x2<f32>', 8, 16], ['mat3x2<f32>', 8, 24], ['mat4x2<f32>', 8, 32],
      ['mat2x3<f32>', 16, 32], ['mat3x3<f32>', 16, 48], ['mat4x3<f32>', 16, 64],
      ['mat2x4<f32>', 16, 32], ['mat3x4<f32>', 16, 48], ['mat4x4<f32>', 16, 64],
      ['mat2x2<f16>', 4, 8], ['mat3x2<f16>', 4, 12], ['mat4x2<f16>', 4, 16],
      ['mat2x3<f16>', 8, 16], ['mat3x3<f16>', 8, 24], ['mat4x4<f16>', 8, 32],
      ['mat4x4f', 16, 64], ['mat2x2h', 4, 8],
    ];
    for (const [type, align, size] of table) {
      for (const rule of LAYOUT_RULES) {
        const info = wgslTypeInfo(type, defs, rule);
        expect(info.align, `${type} 的 AlignOf（${RULE_LABEL[rule]}）`).toBe(align);
        expect(info.size, `${type} 的 SizeOf（${RULE_LABEL[rule]}）`).toBe(size);
      }
    }
    // 两种规则的唯一差别：32 位标量的 vec2，成员偏移的 required align
    expect(wgslTypeInfo('vec2<f32>', defs, 'current').requiredAlign).toBe(8);
    expect(wgslTypeInfo('vec2<f32>', defs, 'legacy').requiredAlign).toBe(16);
    expect(wgslTypeInfo('vec3<f32>', defs, 'legacy').requiredAlign).toBe(16);
    expect(wgslTypeInfo('vec2<f16>', defs, 'legacy').requiredAlign).toBe(4);
  });

  it('§14.4.2 示例（@size / @align / 嵌套 struct / 数组）：uniform 下 B = align 16 / size 208，成员偏移逐项吻合', () => {
    const wgsl = [
      'struct A { // align(8) size(32)',
      '  u: f32,            // offset(0)',
      '  v: f32,            // offset(4)',
      '  w: vec2<f32>,      // offset(8)',
      '  @size(16) x: f32   // offset(16) size(16)',
      '}',
      'struct B { // align(16) size(208)',
      '  a: vec2<f32>,      // offset(0)',
      '  b: vec3<f32>,      // offset(16)',
      '  c: f32,            // offset(28)',
      '  d: f32,            // offset(32)',
      '  @align(16) e: A,   // offset(48)',
      '  f: vec3<f32>,      // offset(80)',
      '  g: array<A, 3>,    // element stride 32 offset(96)',
      '  h: i32             // offset(192)',
      '}',
    ].join('\n');
    const defs = collectWgslDefs(blankWgslComments(wgsl));
    const a = layoutStruct(structDef(defs, 'A'), defs, 'current');
    expect([a.align, a.size]).toEqual([8, 32]);
    expect(a.offsets).toEqual({ u: 0, v: 4, w: 8, x: 16 });
    expect(a.members[3].size).toBe(16); // @size(16)
    const b = layoutStruct(structDef(defs, 'B'), defs, 'current');
    expect(b.offsets).toEqual({ a: 0, b: 16, c: 28, d: 32, e: 48, f: 80, g: 96, h: 192 });
    expect(b.members[6].size).toBe(96); // 3 × stride 32
    expect([b.align, b.size]).toEqual([16, 208]);
    // 旧规则下 A 的 w（vec2）被对齐到 @16：规则敏感的正是「vec2 后面还有成员」
    const sens = ruleSensitivity(structDef(defs, 'A'), defs);
    expect(sens.layouts.legacy.offsets).toEqual({ u: 0, v: 4, w: 16, x: 24 });
    expect(sens.offsetMembers).toEqual(['w', 'x']);
  });

  it('§14.4.5 示例：uniform 数组步长必须是 16 的倍数——array<f32,8> 抛错，元素包成 @size(16) 的 struct 后步长 16', () => {
    expect(() => layoutOf('struct S { a: array<f32,8>, }')).toThrow(/步长 4 B 不是 16 的倍数/);
    const good = collectWgslDefs([
      'struct wrapped_f32 { @size(16) elem: f32, }',
      'struct S { a: array<wrapped_f32,8>, }',
    ].join('\n'));
    const layout = layoutStruct(structDef(good, 'S'), good, 'current');
    expect(layout.offsets).toEqual({ a: 0 });
    expect(layout.size).toBe(128); // 8 × 16
    expect(wgslTypeInfo('array<wrapped_f32,8>', good, 'current').size).toBe(128);
  });

  it('uniform 约束：struct 类型成员与下一成员的间距 ≥ roundUp(16, SizeOf(S))（规范 Invalid / Valid 示例）', () => {
    expect(() => layoutOf('struct T { x: f32, } struct S { a: T, b: f32, }'))
      .toThrow(/a 与下一成员 b 的间距 4 B 小于 uniform 要求的 16 B/);
    const valid = layoutOf('struct T { x: f32, } struct S { a: T, @align(16) b: f32, }');
    expect(valid.offsets).toEqual({ a: 0, b: 16 });
    expect(valid.size).toBe(32);
  });

  it('alias：类型别名与 alias 到 struct 都按目标类型计算（vec2 别名在旧规则下同样敏感）', () => {
    const defs = collectWgslDefs([
      'struct Inner { p : vec4<f32>, }',
      'alias V2 = vec2<f32>;',
      'alias InnerAlias = Inner;',
      'struct S { k : f32, v : V2, s : InnerAlias, }',
    ].join('\n'));
    const def = structDef(defs, 'S');
    const current = layoutStruct(def, defs, 'current');
    expect(current.offsets).toEqual({ k: 0, v: 8, s: 16 });
    expect(current.size).toBe(32);
    const legacy = layoutStruct(def, defs, 'legacy');
    expect(legacy.offsets).toEqual({ k: 0, v: 16, s: 32 });
    expect(legacy.size).toBe(48);
  });

  it('解析失败一律抛错，不静默跳过', () => {
    expect(() => layoutOf('struct S { a : Mystery, }')).toThrow(/未知的 WGSL 类型「Mystery」/);
    expect(() => layoutOf('struct S { a : array<vec4<f32>>, }')).toThrow(/运行期数组/);
    expect(() => layoutOf('struct S { a : array<vec4<f32>, COUNT>, }')).toThrow(/只支持整数字面量/);
    expect(() => layoutOf('struct S { @align(WIDTH) a : f32, }')).toThrow(/只支持整数字面量/);
    expect(() => layoutOf('struct S { @align(2) a : vec4<f32>, }')).toThrow(/小于类型的自然对齐 16/);
    expect(() => layoutOf('struct S { @size(8) a : vec4<f32>, }')).toThrow(/小于类型大小 16/);
    expect(() => layoutOf('struct S { @location(0) a : vec4<f32>, }')).toThrow(/不支持的属性 @location/);
    expect(() => layoutOf('struct S { a : f32, a : f32, }')).toThrow(/成员名重复/);
    expect(() => layoutOf('struct S { a : atomic<u32>, }')).toThrow(/无法解析的 WGSL 类型/);
    expect(() => layoutOf('struct S { a : array<vec4<f32>, \u0000>, }')).toThrow(/无法静态求值的插值/);
    expect(() => layoutOf('struct S { a : S, }')).toThrow(/直接或间接包含自身/);
    expect(() => layoutOf('struct S { }')).toThrow(/没有成员/);
    expect(() => collectWgslDefs('struct S { a : f32, } struct S { b : f32, }')).toThrow(/两个不同的定义/);
    expect(() => structDef(collectWgslDefs('struct T { a : f32, }'), 'S')).toThrow(/没有 struct S/);
  });

  it('规则敏感判定：vec2 不在 16 的整数倍偏移、后面还有成员时旧规则下后续成员偏移改变；首成员 vec2 或紧跟 vec4 的 vec2 不敏感', () => {
    // §14.4.2 示例 A：u@0 v@4 w@8 x@16（现行）；旧规则 w 对齐到 @16 → x 落到 @24，struct 也从 24 涨到 32
    const a = collectWgslDefs('struct S { u: f32, v: f32, w: vec2<f32>, x: f32, }');
    const sens = ruleSensitivity(structDef(a, 'S'), a);
    expect(sens.layouts.current.offsets).toEqual({ u: 0, v: 4, w: 8, x: 16 });
    expect(sens.layouts.legacy.offsets).toEqual({ u: 0, v: 4, w: 16, x: 24 });
    expect(sens.offsetMembers).toEqual(['w', 'x']);
    expect(sensitivitySummary(sens)).toBe('w: @8 ≠ @16; x: @16 ≠ @24; 大小: 24 ≠ 32');
    expect(isRuleSensitive(sens)).toBe(true);

    // 首成员 vec2（GodRaysParams / BlurParams / UpsampleParams 写法）：两种规则下都在 @0，紧随的 f32 也都在 @8
    const first = collectWgslDefs('struct S { uv: vec2<f32>, k: f32, }');
    expect(isRuleSensitive(ruleSensitivity(structDef(first, 'S'), first))).toBe(false);
    // vec2 紧跟 vec4 / 矩阵之后（OverlayCamera 写法）：偏移已是 16 的倍数
    const afterVec4 = collectWgslDefs('struct S { m: mat4x4<f32>, vp: vec2<f32>, p: vec4<f32>, }');
    expect(isRuleSensitive(ruleSensitivity(structDef(afterVec4, 'S'), afterVec4))).toBe(false);
  });
});

// ── 2. 全仓通扫 ────────────────────────────────────────────────────────────────

describe('全仓通扫：src/ 下所有 var<uniform> 绑定的 struct 在两种规则下逐成员同偏移、同大小', () => {
  it('没有任何规则敏感成员（旧版 Chrome 与 Chrome 157.0.8103.80 上布局一致）', () => {
    const seen = new Set<string>();
    const violations: string[] = [];
    for (const b of scan().bindings) {
      const key = `${b.structFile}:${b.def.offset}:${b.def.name}`;
      if (seen.has(key)) continue;
      seen.add(key);
      if (isRuleSensitive(b.sensitivity)) {
        violations.push(`${b.structFile}:${b.structLine} struct ${b.def.name}`
          + `（如 ${b.file}:${b.line} ${b.owner} 的 ${b.varName}）→ ${sensitivitySummary(b.sensitivity)}`);
      }
    }
    expect(seen.size, '逐个算过的 struct 数').toBe(scan().structCount);
    expect(violations, 'uniform 布局随浏览器对齐规则漂移：vec2 后面还有成员的，给 vec2 加 @align(16) 或改成 vec4\n'
      + `${violations.join('\n')}`).toEqual([]);
  });

  it('覆盖面：绑定 / struct / 模板数不低于已知基线，含 src/effect、跨文件插值的 struct、函数内模板', () => {
    const s = scan();
    // 基线 = 2026-11-25 实测（71 处绑定、67 个 struct 定义、54 个带绑定的模板）。
    // 通扫器自带的覆盖对账保证「源文件里每处 var<uniform> 都被扫到」，这里的下限
    // 只防通扫范围被悄悄缩小。
    expect(s.bindings.length).toBeGreaterThanOrEqual(71);
    expect(s.structCount).toBeGreaterThanOrEqual(67);
    expect(s.templateCount).toBeGreaterThanOrEqual(54);
    expect(s.fileCount).toBeGreaterThan(100);

    // src/effect 里的 WGSL 也在通扫范围内
    const boat = s.bindings.find((b) => b.file === 'effect/BoatReflection.ts' && b.typeName === 'ReflUniforms');
    expect(boat, 'effect/BoatReflection.ts 的 ReflUniforms').toBeDefined();

    // 跨文件插值：LightingShader 的 AP 模块绑定的 struct 定义在 AtmosphereSkyShader
    const ap = s.bindings.find((b) => b.file === 'shaders/LightingShader.ts' && b.varName === 'aerialParams');
    expect(ap?.structFile).toBe('shaders/AtmosphereSkyShader.ts');

    // 函数返回的模板（cloudShadowReceiverModule / buildSwashShader / buildWakeFieldShader）
    const inFunctions = s.bindings.filter((b) => b.owner.includes('()'));
    expect(inFunctions.map((b) => b.typeName))
      .toEqual(expect.arrayContaining(['CloudShadowParams', 'SwashParams', 'WakeParams']));

    // 数组、嵌套 struct、vec3 别名都算得出来（算不出通扫器会抛错）
    const names = new Set(s.bindings.map((b) => b.def.name));
    for (const name of ['LightingUniforms', 'OceanParams', 'AtmosphereParams', 'ShadowUniforms', 'CameraUniforms']) {
      expect(names.has(name), `struct ${name}`).toBe(true);
    }
  });

  it('守卫自检：修复前的 CompositeParams（sunUv: vec2 后跟 7 个 f32）被判为规则敏感；现行写法（sunUv: vec4）不敏感', () => {
    const old = [
      'struct CompositeParams {',
      '  bloomIntensity : f32,',
      '  flareIntensity : f32,',
      '  sunUv          : vec2<f32>,',
      '  ghosts         : f32,',
      '  time           : f32,',
      '  dirtStrength   : f32,',
      '  aspect         : f32,',
      '  godRayIntensity: f32,',
      '  pad            : f32,',
      '}',
    ].join('\n');
    const oldDefs = collectWgslDefs(old);
    const oldSens = ruleSensitivity(structDef(oldDefs, 'CompositeParams'), oldDefs);
    expect(oldSens.layouts.current.offsets.sunUv).toBe(8);
    expect(oldSens.layouts.legacy.offsets.sunUv).toBe(16);
    expect(oldSens.offsetMembers)
      .toEqual(['sunUv', 'ghosts', 'time', 'dirtStrength', 'aspect', 'godRayIntensity', 'pad']);
    expect([oldSens.layouts.current.size, oldSens.layouts.legacy.size]).toEqual([40, 48]);
    expect(isRuleSensitive(oldSens)).toBe(true);

    // 旧写法配旧 CPU 写法（CompositePass 原来的 data[i]：sunUv 占 float[2..3]，
    // ghosts 在 float[4] = @16……）：现行规则下全对，旧规则下 7 个成员全错位
    // ——这就是「Chrome 157 上对、旧版 Chrome 上 sunUv 读到 ghosts / time」
    const oldCpu = {
      bloomIntensity: 0, flareIntensity: 4, sunUv: 8, ghosts: 16, time: 20,
      dirtStrength: 24, aspect: 28, godRayIntensity: 32, pad: 36,
    };
    const diffs = reconcileOffsets(structDef(oldDefs, 'CompositeParams'), oldDefs, oldCpu, 48);
    expect(diffs).toHaveLength(7);
    expect(diffs.every((d) => d.includes(RULE_LABEL.legacy))).toBe(true);

    // 现行写法（通扫到的真实文本）
    const now = scan().bindings.find((b) => b.typeName === 'CompositeParams');
    expect(now, 'CompositeParams 绑定').toBeDefined();
    expect(now && isRuleSensitive(now.sensitivity)).toBe(false);
  });
});

// ── 3. 后处理 Params / OverlayCamera 三方对账 ─────────────────────────────────

const PARAM_CASES = [
  {
    typeName: 'CompositeParams',
    shader: COMPOSITE_SHADER,
    offsets: COMPOSITE_PARAMS_OFFSETS,
    uboSize: COMPOSITE_PARAMS_UBO_SIZE,
  },
  {
    typeName: 'BlurParams',
    shader: BLUR_SHADER,
    offsets: BLUR_PARAMS_OFFSETS,
    uboSize: BLUR_PARAMS_UBO_SIZE,
  },
  {
    typeName: 'UpsampleParams',
    shader: UPSAMPLE_SHADER,
    offsets: UPSAMPLE_PARAMS_OFFSETS,
    uboSize: UPSAMPLE_PARAMS_UBO_SIZE,
  },
  {
    typeName: 'OverlayCamera',
    shader: OVERLAY_SHADER,
    offsets: OVERLAY_CAMERA_OFFSETS,
    uboSize: OVERLAY_CAMERA_UBO_SIZE,
  },
  {
    typeName: 'TaaParams',
    shader: TAA_SHADER,
    offsets: TAA_PARAMS_OFFSETS,
    uboSize: TAA_PARAMS_UBO_SIZE,
  },
] as const;

describe('后处理 Params / OverlayCamera：CPU 导出偏移常量 ↔ 计算器（两种规则）↔ pass 实际写入', () => {
  it.each(PARAM_CASES)(
    '$typeName：每个导出偏移常量都对应同名成员且两种规则下偏移相等，struct 大小 ≤ 导出的 buffer 大小',
    (c) => {
      const defs = collectWgslDefs(blankWgslComments(c.shader));
      const def = structDef(defs, c.typeName);
      expect(reconcileOffsets(def, defs, c.offsets, c.uboSize)).toEqual([]);
      // 反向：shader 读取的每个成员都必须有 CPU 常量，否则 CPU↔GPU 的对应关系无从对账
      const documented = new Set(Object.keys(c.offsets));
      for (const name of readMembers(c.shader, c.typeName)) {
        expect(documented.has(name), `${c.typeName}.${name} 被 shader 读取，但没有 CPU 偏移常量`).toBe(true);
      }
    },
  );

  it('CompositeParams 新布局钉值：sunUv @16（vec4），ghosts @32 … godRayIntensity @48，godRaySoftLimit @52，struct 64 B', () => {
    expect(COMPOSITE_PARAMS_OFFSETS).toEqual({
      bloomIntensity: 0, flareIntensity: 4, sunUv: 16, ghosts: 32, time: 36,
      dirtStrength: 40, aspect: 44, godRayIntensity: 48, godRaySoftLimit: 52,
    });
    expect(COMPOSITE_PARAMS_UBO_SIZE).toBe(64); // 原 48 B（sunUv 是 vec2 时）；@52 原 pad 槽由波 F-B 启用
  });

  it('CompositePass：createBuffer 大小 = COMPOSITE_PARAMS_UBO_SIZE，writeBuffer 载荷逐成员落在导出偏移上', () => {
    const h = makeRecordingDevice();
    const p: CompositeFrameParams = {
      bloomIntensity: 0.25, flareIntensity: 0.5, sunUv: [0.75, 0.125], ghosts: 6, time: 1.5,
      dirtStrength: 0.375, aspect: 2, godRayIntensity: 0.875, godRaySoftLimit: 0.55,
    };
    new CompositePass(h.device, 'rgba16float').execute(makeStubEncoder(), {} as GPUBindGroup, {} as GPUTextureView, p);

    expect(h.buffers).toEqual([{ label: 'PostProcess.Composite.UBO', size: COMPOSITE_PARAMS_UBO_SIZE }]);
    expect(h.writes).toHaveLength(1);
    const data = h.writes[0].f32;
    expect(data.byteLength).toBe(COMPOSITE_PARAMS_UBO_SIZE);
    const o = COMPOSITE_PARAMS_OFFSETS;
    expect(data[o.bloomIntensity >> 2]).toBe(0.25);
    expect(data[o.flareIntensity >> 2]).toBe(0.5);
    expect(data[o.sunUv >> 2]).toBe(0.75);
    expect(data[(o.sunUv >> 2) + 1]).toBe(0.125);
    expect(data[o.ghosts >> 2]).toBe(6);
    expect(data[o.time >> 2]).toBe(1.5);
    expect(data[o.dirtStrength >> 2]).toBe(0.375);
    expect(data[o.aspect >> 2]).toBe(2);
    expect(data[o.godRayIntensity >> 2]).toBe(0.875);
    expect(data[o.godRaySoftLimit >> 2]).toBe(Math.fround(0.55)); // 波 F-B：@52（原 pad 槽）；f32 舍入后逐位比较
    // sunUv 的 zw 不写（保持 0）
    expect(data[(o.sunUv >> 2) + 2]).toBe(0);
    expect(data[(o.sunUv >> 2) + 3]).toBe(0);
  });

  it('DownsamplePass / UpsamplePass：createBuffer 大小 = 导出常量，texel / blend 落在导出偏移上', () => {
    const down = makeRecordingDevice();
    new DownsamplePass(down.device, 'rgba16float')
      .execute(makeStubEncoder(), {} as GPUBindGroup, {} as GPUTextureView, 1280, 720);
    expect(down.buffers).toEqual([{ label: 'PostProcess.Down.UBO', size: BLUR_PARAMS_UBO_SIZE }]);
    expect(down.writes).toHaveLength(1);
    const d = down.writes[0].f32;
    expect(d.byteLength).toBe(BLUR_PARAMS_UBO_SIZE);
    const dt = BLUR_PARAMS_OFFSETS.texel >> 2;
    expect(d[dt]).toBe(Math.fround(1 / 1280));
    expect(d[dt + 1]).toBe(Math.fround(1 / 720));

    const up = makeRecordingDevice();
    new UpsamplePass(up.device, 'rgba16float')
      .execute(makeStubEncoder(), {} as GPUBindGroup, {} as GPUTextureView, 640, 360, 0.5);
    expect(up.buffers).toEqual([{ label: 'PostProcess.Up.UBO', size: UPSAMPLE_PARAMS_UBO_SIZE }]);
    expect(up.writes).toHaveLength(1);
    const u = up.writes[0].f32;
    expect(u.byteLength).toBe(UPSAMPLE_PARAMS_UBO_SIZE);
    const ut = UPSAMPLE_PARAMS_OFFSETS.texel >> 2;
    expect(u[ut]).toBe(Math.fround(1 / 640));
    expect(u[ut + 1]).toBe(Math.fround(1 / 360));
    expect(u[UPSAMPLE_PARAMS_OFFSETS.blend >> 2]).toBe(0.5);
  });

  it('OverlayPass：createBuffer 大小 = OVERLAY_CAMERA_UBO_SIZE，viewProj / viewport / params.x 落在导出偏移上', () => {
    const h = makeRecordingDevice();
    const ctx = {
      device: h.device,
      drawingBufferWidth: 800,
      drawingBufferHeight: 600,
      writeBuffer: (buffer: { label?: string }, _offset: number, data: ArrayBufferView) => {
        const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
        h.writes.push({ label: buffer.label, f32: new Float32Array(bytes) });
      },
      createSampler: () => ({}),
    } as unknown as Context;
    const overlay = new OverlayPass(ctx, new EntityCollection(), {} as GBufferPass, 'bgra8unorm');
    overlay.prepare();
    expect(h.buffers).toContainEqual({ label: 'Overlay.CameraUBO', size: OVERLAY_CAMERA_UBO_SIZE });

    const viewProj = Float32Array.from({ length: 16 }, (_, i) => i + 1);
    overlay.updateCamera({ viewProjectionMatrix: { values: viewProj } } as unknown as Camera);

    expect(h.writes).toHaveLength(1);
    expect(h.writes[0].label).toBe('Overlay.CameraUBO');
    const data = h.writes[0].f32;
    expect(data.byteLength).toBe(OVERLAY_CAMERA_UBO_SIZE);
    const o = OVERLAY_CAMERA_OFFSETS;
    const vp = o.viewProj >> 2;
    expect(Array.from(data.subarray(vp, vp + 16))).toEqual(Array.from(viewProj));
    expect(data[o.viewport >> 2]).toBe(800);
    expect(data[(o.viewport >> 2) + 1]).toBe(600);
    expect(data[o.params >> 2]).toBe(Math.fround(1e-4)); // OverlayPass.DEPTH_BIAS（params.x；f32 精度）
    // TAA 关 / 非时域帧：抖动 (0,0)，深度取样坐标逐位回到未抖动位置
    expect(data[(o.params >> 2) + 1]).toBe(0);
    expect(data[(o.params >> 2) + 2]).toBe(0);

    // TAA 开：抖动落 params.yz（像素，y 向下）——标注遮挡判定按 p − j 取深度
    overlay.setCameraJitter({ x: 0.25, y: -0.375 });
    overlay.updateCamera({ viewProjectionMatrix: { values: viewProj } } as unknown as Camera);
    expect(h.writes).toHaveLength(2);
    const jd = h.writes[1].f32;
    expect(jd[(o.params >> 2) + 1]).toBe(Math.fround(0.25));
    expect(jd[(o.params >> 2) + 2]).toBe(Math.fround(-0.375));
    overlay.setCameraJitter(null);
  });

  it('OverlayShader：深度取样读 params.yz 抖动并 2×2 双线性；j=(0,0) 时 frac=0（与原 textureLoad 同坐标）', () => {
    expect(OVERLAY_SHADER).toContain('camera.params.yz');
    expect(OVERLAY_SHADER).toMatch(/floor\(g\)/);
    // 4 个 textureLoad + 两次 mix（双线性），不再是单点 textureLoad
    const loads = [...OVERLAY_SHADER.matchAll(/textureLoad\(gbufDepth/g)].length;
    expect(loads).toBe(4);
    expect(OVERLAY_SHADER).toMatch(/mix\(mix\(d00, d10, f\.x\), mix\(d01, d11, f\.x\), f\.y\)/);
  });
});
