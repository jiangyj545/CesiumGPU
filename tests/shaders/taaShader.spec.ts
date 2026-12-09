import { beforeAll, describe, expect, it } from 'vitest';
import {
  TAA_PARAMS_OFFSETS,
  TAA_PARAMS_UBO_SIZE,
  TAA_SHADER,
} from '../../src/shaders/TAAShader';
import { TAAPass } from '../../src/scene/passes/TAAPass';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Context } from '../../src/renderer/Context';
import {
  blankWgslComments,
  collectWgslDefs,
  reconcileOffsets,
  structDef,
} from './wgslUniformLayout';

/**
 * T4 TAA 着色器静态守卫（设计稿 `.omc/plans/tier3/wave2-taa.md` §7 T4）。
 *
 * 背景：WGSL 入口点的 IO 属性是 node 自检的盲区（真机每帧上千条错误而 tsc /
 * vitest 全绿），uniform 布局漂移同理（Chrome 157+ vec2 对齐规则）。本 spec:
 *   1. 入口 IO 属性齐全、fragment 的两个 `@location` 与管线 targets 对账；
 *   2. TaaParams 的 CPU 偏移常量 ↔ 布局计算器（两种规则）↔ TAAPass 写入载荷；
 *   3. 禁用项：裸 `textureSample(` / 屏幕空间导数 / fragment 返回裸 vec4。
 */

// ── node 环境无 WebGPU 全局枚举：桩范式照 tests/shaders/uniformLayoutSweep.spec.ts ──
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

/** 取 `struct Name { ... }` 的成员行（去空行 / 注释行；成员一行一个）。 */
function structMembers(wgsl: string, name: string): string[] {
  const m = new RegExp(`struct\\s+${name}\\s*\\{([\\s\\S]*?)\\}`).exec(blankWgslComments(wgsl));
  if (!m) throw new Error(`struct ${name} 不存在`);
  return m[1]
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('//'));
}

/** shader 里以 `varName.member` 读取过的成员名（与 uniformLayoutSweep 同口径）。 */
function readMembers(wgsl: string, typeName: string): Set<string> {
  const blanked = blankWgslComments(wgsl);
  const varName = new RegExp(`var<uniform>\\s+(\\w+)\\s*:\\s*${typeName}\\s*;`).exec(blanked)?.[1];
  if (!varName) throw new Error(`${typeName} 没有对应的 var<uniform> 绑定`);
  return new Set([...blanked.matchAll(new RegExp(`\\b${varName}\\.(\\w+)`, 'g'))].map((m) => m[1]));
}

describe('TAA 着色器：入口 IO 属性', () => {
  it('fragment 返回结构的每个成员带 @location，集合 = {0,1}（显示 + 历史两个附件）', () => {
    const m = /@fragment\s+fn\s+(\w+)\s*\(([\s\S]*?)\)\s*->\s*(\w+)/.exec(TAA_SHADER);
    expect(m).not.toBeNull();
    const retType = m![3];
    expect(retType).not.toBe('vec4');
    expect(m![2]).toContain('TaaVsOut'); // 入口参数是结构体（属性在结构成员上）
    const members = structMembers(TAA_SHADER, retType);
    expect(members.length).toBeGreaterThan(0);
    const locs = new Set<number>();
    for (const member of members) {
      const loc = /@location\((\d+)\)/.exec(member);
      const builtin = /@builtin\(/.exec(member);
      expect(loc || builtin, `成员缺 IO 属性：${member}`).not.toBeNull();
      if (loc) locs.add(Number(loc[1]));
    }
    expect([...locs].sort()).toEqual([0, 1]);
  });

  it('vertex 入口参数带 @builtin(vertex_index)、返回结构含 @builtin(position)', () => {
    const m = /@vertex\s+fn\s+(\w+)\s*\(([\s\S]*?)\)\s*->\s*(\w+)/.exec(TAA_SHADER);
    expect(m).not.toBeNull();
    expect(m![2]).toContain('@builtin(vertex_index)');
    const members = structMembers(TAA_SHADER, m![3]);
    expect(members.some((l) => l.includes('@builtin(position)'))).toBe(true);
    // 其余成员（如 uv）必须带 @location
    for (const member of members) {
      expect(/@location\(|@builtin\(/.test(member), `成员缺 IO 属性：${member}`).toBe(true);
    }
  });

  it('fragment 的参数是带属性的结构（TaaVsOut 的 uv 带 @location(0)）', () => {
    expect(/struct\s+TaaVsOut\s*\{/.test(TAA_SHADER)).toBe(true);
    const members = structMembers(TAA_SHADER, 'TaaVsOut');
    expect(members.some((l) => /@location\(0\)\s+uv\b/.test(l))).toBe(true);
  });
});

describe('TAA 着色器：禁用项', () => {
  it('只用 textureLoad / textureSampleLevel，不用裸 textureSample(', () => {
    expect(/(?<![\w.])textureSample\s*\(/.test(TAA_SHADER)).toBe(false);
    expect(TAA_SHADER).toContain('textureSampleLevel');
  });

  it('不使用屏幕空间导数（resolve 只读显式坐标，避免非一致控制流下未定义）', () => {
    expect(/\b(dpdx|dpdy|fwidth)\s*\(/.test(TAA_SHADER)).toBe(false);
  });
});

// ── 记录型桩 device（layout / 写入对账，手法照 uniformLayoutSweep）──────────────

interface RecordedWrite { label: string | undefined; f32: Float32Array }

function makeRecordingDevice(): {
  device: GPUDevice;
  buffers: { label: string | undefined; size: number }[];
  pipelines: GPURenderPipelineDescriptor[];
} {
  const buffers: { label: string | undefined; size: number }[] = [];
  const pipelines: GPURenderPipelineDescriptor[] = [];
  const device = {
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => { pipelines.push(d); return {}; },
    createBindGroup: () => ({}),
    createSampler: () => ({}),
    createTexture: (d: GPUTextureDescriptor) => ({
      label: d.label,
      format: d.format,
      size: d.size,
      createView: () => ({}),
      destroy: () => undefined,
    }),
    createBuffer: (d: GPUBufferDescriptor) => {
      buffers.push({ label: d.label, size: d.size });
      return { label: d.label, size: d.size, destroy: () => undefined };
    },
    queue: { writeBuffer: () => undefined, writeTexture: () => undefined },
  } as unknown as GPUDevice;
  return { device, buffers, pipelines };
}

function makeStubEncoder(): GPUCommandEncoder {
  const pass = {
    setPipeline: () => undefined, setBindGroup: () => undefined,
    draw: () => undefined, end: () => undefined,
  };
  return { beginRenderPass: () => pass } as unknown as GPUCommandEncoder;
}

describe('TaaParams UBO：偏移常量 ↔ 计算器 ↔ TAAPass 写入', () => {
  it('TAA_PARAMS_UBO_SIZE = 288；两种对齐规则下逐成员偏移相等，struct 大小 ≤ 288', () => {
    expect(TAA_PARAMS_UBO_SIZE).toBe(288);
    const defs = collectWgslDefs(blankWgslComments(TAA_SHADER));
    const def = structDef(defs, 'TaaParams');
    expect(reconcileOffsets(def, defs, TAA_PARAMS_OFFSETS, TAA_PARAMS_UBO_SIZE)).toEqual([]);
    // 反向：shader 读取的每个成员都必须有 CPU 偏移常量
    const documented = new Set(Object.keys(TAA_PARAMS_OFFSETS));
    for (const name of readMembers(TAA_SHADER, 'TaaParams')) {
      expect(documented.has(name), `TaaParams.${name} 被读取但无 CPU 偏移常量`).toBe(true);
    }
    // 逐字段钉值（= 设计稿 §5.3 表 + 第 3 轮新增 movingLimits @272）
    expect(TAA_PARAMS_OFFSETS).toEqual({
      prevViewRotProj: 0, curViewRotT: 64, camDelta: 128, prevCamHi: 144,
      prevCamLo: 160, projParams: 176, viewport: 192, jitter: 208, blend: 224, misc: 240,
      debugView: 256, movingLimits: 272,
    });
  });

  it('maxWeight 三档：静止 p.misc.z / 运动 movingLimits.x（select 条件 motion ≤ 0.01）/ 新内容抑制退回 movingMax', () => {
    // 逐字钉住选路。第 4 轮定稿：运动上限固定、不放宽（曾按「历史与邻域自洽」放宽到 255，
    // 已撤——运动中历史每帧被重投影重采样，稳态细节 ≈ 1/(W+1)，拉长历史 = 糊掉运动清晰度）。
    expect(TAA_SHADER).toContain('p.misc.z');
    expect(TAA_SHADER).toContain('p.movingLimits.x');
    expect(TAA_SHADER).toContain('let movingMax = max(p.movingLimits.x, 1.0);');
    expect(TAA_SHADER).toMatch(/let cap0 = select\(movingMax, p\.misc\.z, motion <= 0\.01\);/);
    // 放宽写法不得残留（inRange / conf / moveWeight 是第 4 轮初版的标识符）。
    expect(TAA_SHADER).not.toMatch(/\b(inRange|conf|moveWeight)\b/);
    // 新内容抑制：裁剪后的历史贴在邻域某一侧极值，且本像素中心样本的亮度明显偏离裁剪前的
    // 历史亮度 → 两档都退回 movingMax。第 6 轮：只在局部跨度 ≥ 1/16（≈16 级）时启用，极值
    // 容差随跨度走 max(1%, 10%·跨度)——低对比纹理里 1% 的绝对容差过松，曾把 2–5% 静止像素
    // 长期钉在 movingMaxWeight。
    expect(TAA_SHADER).toMatch(
      /let rangeC = max\(max\(rgbMax\.x - rgbMin\.x, rgbMax\.y - rgbMin\.y\), rgbMax\.z - rgbMin\.z\);/,
    );
    expect(TAA_SHADER).toMatch(
      /let tol = max\(vec3<f32>\(0\.01\) \* \(vec3<f32>\(1\.0\) \+ abs\(histC\)\), vec3<f32>\(0\.1\) \* rangeC\);/,
    );
    expect(TAA_SHADER).toMatch(/let atExtreme = all\(histC <= rgbMin \+ tol\) \|\| all\(histC >= rgbMax - tol\);/);
    // curDiffY 用中心样本 centerC，不用含邻域泄漏的 gather 估计 cur（高对比线旁的静止纯背景
    // 像素会长期超阈值而被钉在 movingMax）；与 CPU 参考的 cur 入参同口径。
    expect(TAA_SHADER).toMatch(/let curDiffY = abs\(toYCoCg\(centerC\)\.x - hy\.x\);/);
    expect(TAA_SHADER).not.toMatch(/toYCoCg\(cur\)/);
    expect(TAA_SHADER).toMatch(/let suppress = rangeC >= 0\.0625 && atExtreme && curDiffY > max\(0\.02, 0\.05 \* hy\.x\);/);
    expect(TAA_SHADER).toMatch(/let maxWeight = select\(cap0, min\(cap0, movingMax\), suppress\);/);
    // 内容年龄上限：p.movingLimits.y（CPU 写 9 × 1.1^age）；运动像素不低于 movingMax。
    expect(TAA_SHADER).toMatch(
      /let contentCap = max\(p\.movingLimits\.y, select\(0\.0, movingMax, motion > 0\.01\)\);/,
    );
    expect(TAA_SHADER).toMatch(/let capW = min\(maxWeight, max\(contentCap, 1\.0\)\);/);
    // 第 3 轮：运动上限改读新槽，旧的 1/feedback − 1 推导已移除，不复活。
    expect(TAA_SHADER).not.toContain('1.0 / max(p.blend.x, 1e-3) - 1.0');
    // 调试视图不再占用 misc.z（该槽是历史权重），改读 debugView.x。
    expect(TAA_SHADER).toContain('p.debugView.x');
  });

  it('盒分两个口径：接受判定用带下限的 boxHalf（削减 kept / 调试 2 标红），裁剪位置用紧盒 extTight', () => {
    // 第 7 轮真机：σ≈0 的平坦区被量化噪声（f16 历史 / 8 bit 纹理）间歇拒绝，3.6–5.8% 像素 kept<20。
    expect(TAA_SHADER).toContain(
      'let extTight = max(mix(p.blend.z, p.blend.w, motion) * sigma, vec3<f32>(1e-4));',
    );
    expect(TAA_SHADER).toContain(
      'let boxHalf = max(extTight, max(vec3<f32>(0.00588235294), vec3<f32>(0.01) * abs(mean)));',
    );
    expect(TAA_SHADER).toMatch(
      /let ratio = abs\(dY\) \/ boxHalf;\s*let boxOut = max\(ratio\.x, max\(ratio\.y, ratio\.z\)\);/,
    );
    expect(TAA_SHADER).toMatch(
      /let ratioTight = abs\(dY\) \/ extTight;\s*let boxOutTight = max\(ratioTight\.x, max\(ratioTight\.y, ratioTight\.z\)\);/,
    );
    // 裁剪位置用 boxOutTight（残色压到 ≈ 邻域均值）；是否裁剪、kept 的削减与调试视图 2 的标红
    // 都看带下限的判定 boxOut：判定在盒内 → 历史原样参与混合，判定出盒 → 裁到紧盒边
    expect(TAA_SHADER).toMatch(
      /let histC = toRGB\(select\(hy, mean \+ dY \/ max\(boxOutTight, 1\.0\), boxOut > 1\.0\)\);/,
    );
    expect(TAA_SHADER).toContain('let kept = keptRaw * clamp(2.0 - boxOut, 0.5, 1.0);');
    expect(TAA_SHADER).toContain('!onScreen || boxOut > 1.0');
    // 不得回退成「只用带下限的盒裁剪」（残色会留在均值 + 1.5 级上）
    expect(TAA_SHADER).not.toMatch(/dY \/ max\(boxOut, 1\.0\), boxOut > 1\.0/);
  });

  it('调试视图 1–4 互斥：2 的条件带上界 < 2.5；3 = 位移 × 40 + 运动分类；4 = log2(kept+1)/8', () => {
    expect(TAA_SHADER).toMatch(/p\.debugView\.x > 0\.5 && p\.debugView\.x < 1\.5/);
    // 调试 2 原先是开区间（>= 1.5 即命中），会把 3 / 4 一并吃掉——必须带 < 2.5。
    expect(TAA_SHADER).toMatch(/p\.debugView\.x >= 1\.5 && p\.debugView\.x < 2\.5/);
    expect(TAA_SHADER).not.toMatch(/p\.debugView\.x >= 1\.5\)\s*\{/);
    expect(TAA_SHADER).toMatch(/p\.debugView\.x >= 2\.5 && p\.debugView\.x < 3\.5/);
    // 调试 3：增益 40 才能分辨静止 / 运动分界（0.0025 px）；偏蓝 = motion > 0.01。
    expect(TAA_SHADER).toContain('clamp(motionPx * 40.0, 0.0, 1.0)');
    expect(TAA_SHADER).toContain('clamp(v3 + select(0.0, 0.35, motion > 0.01), 0.0, 1.0)');
    // 调试 4：kept + 1 取 log2（255 → 白、19 → 0.54）；红分量高 = 历史不可用。
    expect(TAA_SHADER).toContain('log2(kept + 1.0) * 0.125');
    expect(TAA_SHADER).toContain('select(0.0, 0.35, !histUsable) + v4 * 0.65');
    // 作用域：调试 3 / 4 读的 kept / histUsable 必须在 if-else 链之前声明（WGSL 无提升）。
    const chainAt = TAA_SHADER.indexOf('if (p.debugView.x > 0.5');
    expect(TAA_SHADER.indexOf('let kept = keptRaw *')).toBeLessThan(chainAt);
    expect(TAA_SHADER.indexOf('let histUsable = ')).toBeLessThan(chainAt);
    expect(TAA_SHADER.indexOf('let motionPx = ')).toBeLessThan(chainAt);
  });

  it('大幅运动硬重置：motionPx ≤ MOTION_RESET_PX 是历史可用的必要条件，否则 kept = 0', () => {
    // 未 clamp 的逐像素位移（已有 motion 是它的饱和版，不能用于量级判定）。
    expect(TAA_SHADER).toContain('let motionPx = length((prevUvRaw - uvCur) * p.viewport.xy);');
    expect(TAA_SHADER).toContain('const MOTION_RESET_PX = 8.0;');
    expect(TAA_SHADER).toMatch(
      /let histUsable = onScreen && p\.blend\.y < 0\.5 && motionPx <= MOTION_RESET_PX;/,
    );
    // keptRaw 读的是 capW（= min(maxWeight, 内容年龄上限)），不再是裸的 maxWeight。
    expect(TAA_SHADER).toMatch(/select\(0\.0, min\(hist4\.a, capW\), histUsable\)/);
  });

  it('远分支重投影：worldPos 只取视轴深度（curViewRotT 第 3 列 = view 第 3 行），位置落回像素中心射线', () => {
    // 第 5 轮真机：G-Buffer 是抖动渲染的，直接投影 worldPos 得到的是采样点 p + j →
    // 3991 km 机位静止时 100% 像素假运动。近分支文本必须不变（本来就是像素中心射线）。
    expect(TAA_SHADER).toContain('let vWorld = (wpos - p.prevCamHi.xyz - p.prevCamLo.xyz) - p.camDelta.xyz;');
    expect(TAA_SHADER).toContain('let distAxis = -dot(vWorld, p.curViewRotT[2].xyz);');
    expect(TAA_SHADER).toMatch(
      /let relFar = \(p\.curViewRotT \* vec4<f32>\(dir \* distAxis, 0\.0\)\)\.xyz \+ p\.camDelta\.xyz;/,
    );
    expect(TAA_SHADER).toMatch(/prevClip = p\.prevViewRotProj \* vec4<f32>\(relFar, 1\.0\);/);
    // 旧的「worldPos 直接投影」写法不得残留
    expect(TAA_SHADER).not.toContain('prevViewRotProj * vec4<f32>(wpos - ');
    expect(TAA_SHADER).toMatch(/let rel = \(p\.curViewRotT \* vec4<f32>\(dir \* dist, 0\.0\)\)\.xyz \+ p\.camDelta\.xyz;/);
    expect(TAA_SHADER).toMatch(/prevClip = p\.prevViewRotProj \* vec4<f32>\(rel, 1\.0\);/);
  });

  it('TAAPass：ParamsUBO 大小 = 288，writeBuffer 载荷逐字节等于调用方传入的 288 B', () => {
    const h = makeRecordingDevice();
    const writes: RecordedWrite[] = [];
    const ctx = {
      device: h.device,
      preferredFormat: 'bgra8unorm',
      writeBuffer: (buffer: { label?: string }, _offset: number, data: ArrayBufferView) => {
        const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
        writes.push({ label: buffer.label, f32: new Float32Array(bytes) });
      },
      getCurrentTextureView: () => ({}),
    } as unknown as Context;
    const gb = { textures: { depthView: {}, worldPosView: {} } } as unknown as GBufferPass;

    const pass = new TAAPass(ctx, gb);
    pass.beginFrame(64, 48, false);
    const params = Float32Array.from({ length: TAA_PARAMS_UBO_SIZE / 4 }, (_, i) => i + 1);
    pass.execute(makeStubEncoder(), params);

    expect(h.buffers).toContainEqual({ label: 'TAAPass.ParamsUBO', size: TAA_PARAMS_UBO_SIZE });
    expect(writes).toHaveLength(1);
    expect(writes[0].label).toBe('TAAPass.ParamsUBO');
    expect(writes[0].f32.byteLength).toBe(TAA_PARAMS_UBO_SIZE);
    expect(Array.from(writes[0].f32)).toEqual(Array.from(params));

    // 管线 fragment.targets = [F_out, rgba16float]（与 fragment 的两个 @location 对账）
    const targetsOf = (d: GPURenderPipelineDescriptor): (GPUTextureFormat | undefined)[] =>
      Array.from(d.fragment!.targets, (t) => (t as GPUColorTargetState | null | undefined)?.format);
    expect(targetsOf(h.pipelines[h.pipelines.length - 1])).toEqual(['bgra8unorm', 'rgba16float']);

    // HDR 模式：输出格式换成 rgba16float（resolve RT），仍是两个附件
    pass.setTargetFormat('rgba16float');
    pass.beginFrame(64, 48, true);
    pass.execute(makeStubEncoder(), params, {} as GPUTextureView);
    expect(targetsOf(h.pipelines[h.pipelines.length - 1])).toEqual(['rgba16float', 'rgba16float']);
  });
});
