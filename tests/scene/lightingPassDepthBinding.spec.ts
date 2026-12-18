/**
 * LightingPass 组 1 深度绑定 + 阴影接收点重建（wave3-shadow S3 / 设计稿 T7）。
 *
 * 背景：CSSM 接收端此前直接拿 G-Buffer 的 worldPos 纹素（f32 绝对 ECEF，量化噪声
 * ±0.2–0.4 m）查阴影图，噪声与最近级联的纹素同量级 → 斜面 acne。第③波把接收点改成
 * 「深度 + 像素中心射线 + 相机相对链」重建的 relEye；深度纹素经光照 pass 的组 1
 * binding 4（texture_depth_2d）送进着色器。
 *
 * 用记录型桩 device（范式同 lightingPassShadowlessExtendedGroup.spec）钉住：
 *   1. 组 1 BGL 恒为 5 项，binding 4 = FRAGMENT 的 depth 纹理——不随阴影 / HDR 开关分叉；
 *   2. prepare 与 resize 重建的两处 Lighting.BG1 都含 binding 4，资源是 G-Buffer 的
 *      depthView（resize 后换成新纹理的视图，execute 绑的就是它）；
 *   3. 着色器侧：带 CSSM 的 8 个变体含重建块并引用 gDepthShadow，其声明（组 1 binding 4）
 *      恰好一处——声明归接收模块 SHADOW_RECEIVER_MODULE（ShadowShader.ts），LightingShader.ts
 *      只使用不声明，钉死「不缺声明 / 不重复声明」（声明与使用分属两个文件，谁都可能漏或多）；
 *      有 / 无云影两段循环的重建块逐字相同；
 *      无阴影的 8 个变体不含 gDepthShadow / relEye；
 *   4. 重建块的矩阵下标按 WGSL 列优先转写后与 f64 真值对账——设计稿 S3 片段里的
 *      projMatrix[5][5] / [2][3] 是行主序笔误（越界 / 等于 −1），本文件钉住更正后的写法。
 *   5. 第③波第 3 轮（地表深度偏置，末版 = 闭式精确反解）：G-Buffer 把本片元实际施加的偏置量 δ 编码在
 *      位置纹理 w 里（没偏置 1.0 / 背景 0 / 偏置像素 0.5 + min(δ·8, 0.37)），光照循环按
 *      `worldS4.w < cssmGroundBiasFlagMax` 识别并用 cssmUndoGroundBias 还原视深；只读 w、不读 xyz、
 *      没有任何阈值（前两版——距离差阈值、以 worldPos 为真值的兜底——被真机证伪）。数值与文本的
 *      对账在 tests/shadow/shadowGroundBias.spec。
 *
 * 不跑真实 WebGPU：绑定是否合法只做文本层面的对应（引用的 gDepthShadow 必须有声明）。
 */
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import { LightingPass } from '../../src/scene/passes/LightingPass';
import type { ShadowReceiverBinding } from '../../src/shadow/ShadowMap';
import { SHADOW_RECEIVER_MODULE } from '../../src/shaders/ShadowShader';
import {
  LIGHTING_SHADER,
  LIGHTING_SHADER_SHADOW,
  LIGHTING_SHADER_SHADOW_CLOUD,
  selectLightingShader,
} from '../../src/shaders/LightingShader';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Context } from '../../src/renderer/Context';

// ── 记录型桩 device ─────────────────────────────────────────────────────────

interface BglRec {
  label: string | undefined;
  entries: GPUBindGroupLayoutEntry[];
}

interface BgRec {
  label: string | undefined;
  layout: BglRec;
  entries: GPUBindGroupEntry[];
}

interface MockHarness {
  ctx: Context;
  /** createBindGroupLayout 的记录（含每次 prepare 重建的）。 */
  bgls: BglRec[];
  /** createBindGroup 的记录（按创建顺序）。 */
  bindGroups: BgRec[];
  /** createRenderPipeline 的记录（每次 prepare 一条）。 */
  pipelines: { label: string | undefined; bindGroupLayouts: BglRec[] }[];
}

function makeHarness(): MockHarness {
  const h: MockHarness = {
    ctx: null as unknown as Context,
    bgls: [],
    bindGroups: [],
    pipelines: [],
  };
  const device = {
    createBuffer: (desc: GPUBufferDescriptor) => ({ label: desc.label ?? '', destroy: vi.fn() }),
    createSampler: (desc: GPUSamplerDescriptor) => ({ label: desc.label }),
    createBindGroupLayout: (desc: GPUBindGroupLayoutDescriptor): BglRec => {
      const rec: BglRec = { label: desc.label, entries: [...desc.entries] };
      h.bgls.push(rec);
      return rec;
    },
    createPipelineLayout: (desc: GPUPipelineLayoutDescriptor) => ({
      label: desc.label,
      bindGroupLayouts: desc.bindGroupLayouts as BglRec[],
    }),
    createShaderModule: (desc: GPUShaderModuleDescriptor) => ({ label: desc.label }),
    createRenderPipeline: (desc: GPURenderPipelineDescriptor) => {
      const layout = desc.layout as unknown as { bindGroupLayouts: BglRec[] };
      h.pipelines.push({ label: desc.label, bindGroupLayouts: layout.bindGroupLayouts });
      // 真管线对象带 getBindGroupLayout：_rebuildGBufferBindGroup 靠它取组 1 布局
      return { label: desc.label, getBindGroupLayout: (i: number) => layout.bindGroupLayouts[i] };
    },
    createBindGroup: (desc: GPUBindGroupDescriptor): BgRec => {
      const rec: BgRec = {
        label: desc.label,
        layout: desc.layout as unknown as BglRec,
        entries: [...desc.entries],
      };
      h.bindGroups.push(rec);
      return rec;
    },
    queue: { writeBuffer: vi.fn(), writeTexture: vi.fn() },
  };
  h.ctx = {
    initialized: true,
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 1280,
    drawingBufferHeight: 720,
    writeBuffer: vi.fn(),
  } as unknown as Context;
  return h;
}

function makeEncoder(): { encoder: GPUCommandEncoder; renderPass: Record<string, ReturnType<typeof vi.fn>> } {
  const renderPass = { setPipeline: vi.fn(), setBindGroup: vi.fn(), draw: vi.fn(), end: vi.fn() };
  const encoder = { beginRenderPass: vi.fn(() => renderPass) } as unknown as GPUCommandEncoder;
  return { encoder, renderPass };
}

let gbSeq = 0;
/** 假 GBufferPass：六个视图 + 采样器，身份互不相同（resize 前后靠身份区分）。 */
function makeGBufferFake(): GBufferPass {
  gbSeq += 1;
  return {
    textures: {
      albedoView: { label: `gb${gbSeq}.albedo` },
      normalView: { label: `gb${gbSeq}.normal` },
      worldPosView: { label: `gb${gbSeq}.worldPos` },
      materialView: { label: `gb${gbSeq}.material` },
      emissiveView: { label: `gb${gbSeq}.emissive` },
      depthView: { label: `gb${gbSeq}.depth` },
    },
    sampler: { label: `gb${gbSeq}.sampler` },
  } as unknown as GBufferPass;
}

beforeAll(() => {
  const g = globalThis as Record<string, unknown>;
  g.GPUTextureUsage ??= { TEXTURE_BINDING: 0x100, STORAGE_BINDING: 0x80, COPY_DST: 0x08, RENDER_ATTACHMENT: 0x10 };
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  g.GPUBufferUsage ??= { MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40, COPY_DST: 0x08 };
});

// ── 常量与小工具 ─────────────────────────────────────────────────────────────

/** 组 1 里深度纹理的 binding 号（LightingPass 的 BGL1 与两处 Lighting.BG1 对应）。 */
const DEPTH_BINDING = 4;

const SHADOW_SRC = {
  ubo: { label: 'shadowUbo' },
  textureView: { label: 'shadowTex' },
  comparisonSampler: { label: 'shadowCmp' },
} as unknown as ShadowReceiverBinding;

/** [名称, HDR, 阴影]：组 1 的形状不该随这两个开关变化。 */
const SHAPES: [string, boolean, boolean][] = [
  ['无阴影 LDR', false, false],
  ['无阴影 HDR', true, false],
  ['有阴影 LDR', false, true],
  ['有阴影 HDR', true, true],
];

function build(hdr: boolean, shadow: boolean): { h: MockHarness; gb: GBufferPass; pass: LightingPass } {
  const h = makeHarness();
  const gb = makeGBufferFake();
  const pass = new LightingPass(h.ctx, gb, 'rgba16float');
  if (hdr) pass.setHdrOutput(true);
  pass.setShadowSource(shadow ? SHADOW_SRC : null);
  // 两个开关都关时 setter 同引用早退，没人触发 prepare（线上由 Scene 构造期显式调用）
  if (h.pipelines.length === 0) pass.prepare();
  return { h, gb, pass };
}

/** 按 label 取最近一条记录（prepare 每次重建都会再建一份）。 */
function lastOf<T extends { label: string | undefined }>(list: T[], label: string): T {
  const found = list.filter((x) => x.label === label);
  if (found.length === 0) throw new Error(`桩里没有 label = ${label} 的记录`);
  return found[found.length - 1];
}

const bindingsOf = (rec: { entries: { binding: number }[] }): number[] => rec.entries.map((e) => e.binding);

// ── 1. 组 1 布局 ─────────────────────────────────────────────────────────────

describe('LightingPass 组 1 BGL：binding 4 = 阴影接收端重建位置用的 G-Buffer 深度', () => {
  it.each(SHAPES)('%s：BGL1 恰 7 项 [0..6]（4 深度 + 5/6 W1 材质/自发光），binding 4 = FRAGMENT 的 depth 纹理', (_name, hdr, shadow) => {
    const { h } = build(hdr, shadow);
    const bgl1 = lastOf(h.bgls, 'Lighting.BGL1');
    expect(bindingsOf(bgl1)).toEqual([0, 1, 2, 3, 4, 5, 6]);
    // 既有 4 项不变
    expect(bgl1.entries[0].texture?.sampleType).toBe('float');
    expect(bgl1.entries[1].texture?.sampleType).toBe('unfilterable-float');
    expect(bgl1.entries[2].texture?.sampleType).toBe('unfilterable-float');
    expect(bgl1.entries[3].sampler?.type).toBe('non-filtering');
    // 新增项：GBuffer.Depth 是 depth32float / 单采样 / 2d（后两项取 WebGPU 缺省值）
    const depth = bgl1.entries[4];
    expect(depth.binding).toBe(DEPTH_BINDING);
    expect(depth.visibility).toBe(GPUShaderStage.FRAGMENT);
    expect(depth.texture).toEqual({ sampleType: 'depth' });
    // W1（材质与色彩改造）：binding 5 / 6 = material / emissive（rgba8unorm，float 可采样），恒声明
    expect(bgl1.entries[5]).toMatchObject({ binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } });
    expect(bgl1.entries[6]).toMatchObject({ binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } });
  });
});

// ── 2. 组 1 bind group ───────────────────────────────────────────────────────

describe('LightingPass 组 1 bind group：binding 4 挂 G-Buffer 的 depthView（5 / 6 挂 material / emissive 视图）', () => {
  it.each(SHAPES)('%s：prepare 建的 Lighting.BG1 含 binding 4，资源 = textures.depthView', (_name, hdr, shadow) => {
    const { h, gb } = build(hdr, shadow);
    const bg1 = lastOf(h.bindGroups, 'Lighting.BG1');
    expect(bindingsOf(bg1)).toEqual([0, 1, 2, 3, 4, 5, 6]);
    const res = bg1.entries.map((e) => e.resource);
    expect(res[0]).toBe(gb.textures.albedoView);
    expect(res[1]).toBe(gb.textures.normalView);
    expect(res[2]).toBe(gb.textures.worldPosView);
    expect(res[3]).toBe(gb.sampler);
    expect(res[4]).toBe(gb.textures.depthView);
    expect(res[5]).toBe(gb.textures.materialView);
    expect(res[6]).toBe(gb.textures.emissiveView);
    // 布局就是上面那份 7 项的 BGL1（bind group 必须逐项满足布局）
    expect(bg1.layout).toBe(lastOf(h.bgls, 'Lighting.BGL1'));
  });

  it('resize 重建的 Lighting.BG1：binding 4 换成新 G-Buffer 的 depthView，execute 绑组 1 用的是它', () => {
    const { h, gb: gbOld, pass } = build(false, true);
    expect(lastOf(h.bindGroups, 'Lighting.BG1').entries[4].resource).toBe(gbOld.textures.depthView);

    // Scene.resize 的顺序：GBufferPass 先重建纹理（这里直接换成新的假 GBuffer），再转发 LightingPass.resize
    const gbNew = makeGBufferFake();
    (pass as unknown as { _gbufferPass: GBufferPass })._gbufferPass = gbNew;
    const before = h.bindGroups.length;
    pass.resize(1920, 1080);
    const added = h.bindGroups.slice(before);
    expect(added).toHaveLength(1);
    expect(added[0].label).toBe('Lighting.BG1');
    expect(bindingsOf(added[0])).toEqual([0, 1, 2, 3, 4, 5, 6]);
    expect(added[0].entries[3].resource).toBe(gbNew.sampler);
    expect(added[0].entries[4].resource).toBe(gbNew.textures.depthView);
    expect(added[0].entries[4].resource).not.toBe(gbOld.textures.depthView);
    expect(added[0].entries[5].resource).toBe(gbNew.textures.materialView);
    expect(added[0].entries[6].resource).toBe(gbNew.textures.emissiveView);
    // 布局取自当前管线的 getBindGroupLayout(1)——就是 prepare 那份 7 项 BGL1
    expect(added[0].layout).toBe(lastOf(h.bgls, 'Lighting.BGL1'));

    const { encoder, renderPass } = makeEncoder();
    pass.execute(encoder, {} as GPUTextureView, 1.0);
    const bound = renderPass.setBindGroup.mock.calls.filter((c) => c[0] === 1);
    expect(bound).toHaveLength(1);
    expect(bound[0][1]).toBe(added[0]);
  });
});

// ── 3. 着色器侧 ──────────────────────────────────────────────────────────────

/** 接收点重建块的首行与末行（有 / 无云影两段循环里的同一段文本）。 */
const BLOCK_HEAD = '  // 阴影查找用的接收点';
const BLOCK_TAIL = '  let viewDist = length(relEye);\n';

function receiverBlock(variant: string): string {
  const a = variant.indexOf(BLOCK_HEAD);
  const b = a < 0 ? -1 : variant.indexOf(BLOCK_TAIL, a);
  if (a < 0 || b < 0) throw new Error('变体里找不到接收点重建块');
  return variant.slice(a, b + BLOCK_TAIL.length);
}

/** [HDR, 阴影, 云影, AP] 的 16 个组合。 */
const COMBOS: [boolean, boolean, boolean, boolean][] = [];
for (const hdr of [false, true]) {
  for (const shadow of [false, true]) {
    for (const cloud of [false, true]) {
      for (const aerial of [false, true]) COMBOS.push([hdr, shadow, cloud, aerial]);
    }
  }
}

describe('阴影变体：接收点 = 深度重建的相机相对位置 relEye', () => {
  it('带 CSSM 的 8 个变体：重建块 + 新签名调用 + gDepthShadow 声明恰好一处；旧的 worldPos 查图写法已移除', () => {
    expect(COMBOS.filter((c) => c[1])).toHaveLength(8);
    for (const [hdr, , cloud, aerial] of COMBOS.filter((c) => c[1])) {
      const code = selectLightingShader(hdr, true, cloud, aerial);
      const label = `hdr=${hdr} cloud=${cloud} aerial=${aerial}`;
      const block = receiverBlock(code);
      expect(block, label).toContain('textureLoad(gDepthShadow, vec2<i32>(in.pos.xy), 0);');
      // 深度线性化 D = proj[14] / (depth + proj[10])，WGSL 列优先下标
      expect(block, label).toContain('camera.projMatrix[3][2] / (depthS + camera.projMatrix[2][2]);');
      // 像素中心射线的 y 分量除 proj[5]
      expect(block, label).toContain('camera.projMatrix[1][1], -1.0);');
      // 相机相对链：viewMatrix 上左 3×3 转置（相机空间向量 → 世界方向），存进 rotCam
      expect(block, label).toContain(
        'transpose(mat3x3<f32>(camera.viewMatrix[0].xyz, camera.viewMatrix[1].xyz, camera.viewMatrix[2].xyz))');
      // 第③波第 3 轮（末版 = 闭式精确反解）：G-Buffer 把本片元**实际施加**的地表深度偏置量 δ 编码在
      // 位置纹理 w 里（没偏置 1.0 / 背景 0 / 偏置像素 0.5 + min(δ·8, 0.37)）；这里按 w 解出 δ 把视深
      // 精确还原。位置纹理用 textureLoad 取同一像素的未滤波值（fs_main 开头那个 textureSample 是
      // 双线性采样结果，不能用）；只读 w、不读 xyz——worldPos 的透视校正插值噪声是半米级（真机证伪）。
      expect(block, label).toContain(
        'let rotCam   = transpose(mat3x3<f32>(camera.viewMatrix[0].xyz, camera.viewMatrix[1].xyz, camera.viewMatrix[2].xyz));');
      expect(block, label).toContain('let worldS4    = textureLoad(gWorldPos, vec2<i32>(in.pos.xy), 0);');
      expect(block, label).toContain('var viewDepthS = distS;');
      expect(block, label).toContain('if (worldS4.w < cssmGroundBiasFlagMax) {');
      expect(block, label).toContain('viewDepthS = cssmUndoGroundBias(distS, worldS4.w, camera.nearFar.x, camera.nearFar.y);');
      expect(block, label).toContain('let relEye   = rotCam * (dirCam * viewDepthS);');
      // 前两版的东西都不许回来：距离差阈值 / 采纳保险 / 射线长度口径 / 以 worldPos 为真值的点乘与兜底
      //（smoothstep·select(fixed, …)）；循环里不得再读 worldS4.xyz
      expect(block, label).not.toContain('worldS4.xyz');
      expect(block, label).not.toContain('viewDepthWp');
      expect(block, label).not.toMatch(/rotCam\[2\]/);
      expect(block, label).not.toContain('viewDepthWp - distS');
      expect(block, label).not.toContain('cssmGroundBiasDetectDist');
      expect(block, label).not.toContain('acceptGroundBiasCorrection');
      expect(block, label).not.toContain('viewDistWp');
      expect(block, label).not.toMatch(/length\(rotCam \* \(dirCam \* distS\)\)/);
      expect(block, label).not.toContain('let fixed');
      expect(block, label).not.toContain('smoothstep(');
      expect(block, label).not.toContain('select(fixed');
      expect(block, label).not.toContain('cssmGroundBiasResidual');
      expect(block, label).not.toMatch(/relEye\s*=[^\n]*\bworldS/);
      expect(block, label).not.toContain('cssmUndoGroundBias(camera.nearFar.y');
      expect(block, label).not.toContain('cssmUndoGroundBias(camera.nearFar.x, camera.nearFar.x');
      // 旧的「转置矩阵直接乘 distS」单行写法不许回来（relEye 现在吃补偿后的 viewDepthS）
      expect(block, label).not.toContain(')) * (dirCam * distS);');
      // 设计稿 S3 片段的字面下标是行主序笔误，不得回潮：[5][5] 对 mat4x4 越界，[2][3] = proj[11] = −1
      expect(block, label).not.toContain('projMatrix[5][5]');
      expect(block, label).not.toContain('projMatrix[2][3]');
      expect(code, label).not.toContain('let viewDist = length(worldPos - camera.cameraPosition.xyz);');
      // 调用点恰好一处、新签名
      expect(code.split('cssmShadowFactor(in.pos.xy, relEye, normal, viewDist)').length - 1, label).toBe(1);
      // gDepthShadow（组 1 binding 4 的深度纹理）必须声明且只声明一次——缺声明 / 重复声明
      // 都是真机着色器创建失败。声明在接收模块（ShadowShader.ts），使用在这里，分属两个文件。
      expect((code.match(/var\s+gDepthShadow\s*:/g) ?? []).length, label).toBe(1);
      expect(code, label).toMatch(/@group\(1\)\s*@binding\(4\)\s+var\s+gDepthShadow\s*:\s*texture_depth_2d\s*;/);
    }
  });

  it('gDepthShadow 的声明归接收模块：SHADOW_RECEIVER_MODULE 恰好一处，LightingShader.ts 源码零声明', () => {
    const decl = /@group\(1\)\s*@binding\(4\)\s+var\s+gDepthShadow\s*:\s*texture_depth_2d\s*;/;
    expect(SHADOW_RECEIVER_MODULE).toMatch(decl);
    expect((SHADOW_RECEIVER_MODULE.match(/var\s+gDepthShadow\s*:/g) ?? []).length).toBe(1);
    // 声明与使用分属两个文件、谁都可能漏或多：使用方（光照着色器）不得再声明一次
    const lightingSrc = readFileSync(join(__dirname, '../../src/shaders/LightingShader.ts'), 'utf8');
    expect((lightingSrc.match(/var\s+gDepthShadow\s*:/g) ?? []).length).toBe(0);
    // 拼接后的带阴影变体恰好一处；无阴影变体不出现
    expect((LIGHTING_SHADER_SHADOW.match(/var\s+gDepthShadow\s*:/g) ?? []).length).toBe(1);
    expect(LIGHTING_SHADER_SHADOW).toMatch(decl);
    expect(LIGHTING_SHADER).not.toContain('gDepthShadow');
  });

  it('有 / 无云影两段循环的重建块逐字相同；调用只差一个云影因子', () => {
    expect(receiverBlock(LIGHTING_SHADER_SHADOW_CLOUD)).toBe(receiverBlock(LIGHTING_SHADER_SHADOW));
    expect(LIGHTING_SHADER_SHADOW).toContain('shadowFactor = cssmShadowFactor(in.pos.xy, relEye, normal, viewDist);');
    expect(LIGHTING_SHADER_SHADOW_CLOUD)
      .toContain('cssmShadowFactor(in.pos.xy, relEye, normal, viewDist)\n        * cloudShadowFactor(worldPos);');
    // fs_main 里其它模块仍在用的 worldPos / viewDir 不动
    expect(LIGHTING_SHADER_SHADOW).toContain('let viewDir  = normalize(camera.cameraPosition.xyz - worldPos);');
  });

  it('无阴影的 8 个变体零回归：不含 gDepthShadow / relEye / cssm，光照循环原样', () => {
    for (const [hdr, , cloud, aerial] of COMBOS.filter((c) => !c[1])) {
      const code = selectLightingShader(hdr, false, cloud, aerial);
      const label = `hdr=${hdr} cloud=${cloud} aerial=${aerial}`;
      expect(code, label).not.toContain('gDepthShadow');
      expect(code, label).not.toContain('relEye');
      expect(code, label).not.toContain('cssmShadowFactor');
      // 地表深度偏置补偿只在带 CSSM 的循环里；无阴影变体不多读 worldPos 纹素
      expect(code, label).not.toContain('cssmGroundBias');
      expect(code, label).not.toContain('textureLoad(gWorldPos');
      const loop = cloud
        ? 'shadowFactor = cloudShadowFactor(worldPos);'
        : 'color += computeDirectionalLight(lighting.lights[i], normal, viewDir, albedo);';
      expect(code, label).toContain(loop);
    }
    // 缺省无阴影变体（LIGHTING_SHADER）：组 1 多出的 binding 4 它既不声明也不读
    expect(LIGHTING_SHADER).not.toContain('gDepthShadow');
    expect(LIGHTING_SHADER).not.toContain('relEye');
    expect(LIGHTING_SHADER).not.toContain('@binding(4)');
  });
});

// ── 4. 重建块下标的数值对账 ──────────────────────────────────────────────────

/** 米 → 归一化 ECEF（Camera.EARTH_SCALE 同值：相机 projMatrix / viewMatrix 都是归一化单位）。 */
const EARTH_RADIUS_M = 6378137;

/** 3×3（行主序的行数组）乘向量。 */
function mul3(m: number[][], v: number[]): number[] {
  return m.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
}

/**
 * 按重建块文本里的矩阵下标求 relEye（WGSL 语义：m[列][行] = values[列·4+行]）。
 * 下标从文本解析而不是手抄——WGSL 在 node 里编译不了，这样改了下标测试会跟着变。
 */
function evalRelEye(
  block: string, proj: Matrix4, view: Matrix4,
  fragXY: [number, number], size: [number, number], depth: number,
): number[] {
  const pair = (re: RegExp): [number, number] => {
    const m = re.exec(block);
    if (!m) throw new Error(`重建块里找不到 ${re.source}`);
    return [Number(m[1]), Number(m[2])];
  };
  const pm = (c: number, r: number): number => proj.values[c * 4 + r];
  const [nc, nr] = pair(/camera\.projMatrix\[(\d+)\]\[(\d+)\]\s*\/\s*\(depthS/);
  const [ac, ar] = pair(/depthS\s*\+\s*camera\.projMatrix\[(\d+)\]\[(\d+)\]/);
  const [xc, xr] = pair(/ndcS\.x\s*\/\s*camera\.projMatrix\[(\d+)\]\[(\d+)\]/);
  const [yc, yr] = pair(/ndcS\.y\s*\/\s*camera\.projMatrix\[(\d+)\]\[(\d+)\]/);
  const ndcX = fragXY[0] * 2.0 / size[0] - 1.0;
  const ndcY = 1.0 - fragXY[1] * 2.0 / size[1];
  const dist = pm(nc, nr) / (depth + pm(ac, ar));
  const dirCam = [ndcX / pm(xc, xr), ndcY / pm(yc, yr), -1.0];
  // transpose(mat3x3(viewMatrix[0].xyz, [1].xyz, [2].xyz))：mat3x3 以列为入参 →
  // 行数组 mat[i][j] = viewMatrix 列 j 的第 i 分量；转置后再乘向量
  const vm = (c: number, r: number): number => view.values[c * 4 + r];
  const cols = [0, 1, 2].map((c) => [vm(c, 0), vm(c, 1), vm(c, 2)]);
  const mat = [0, 1, 2].map((i) => cols.map((col) => col[i]));
  const transposed = [0, 1, 2].map((j) => mat.map((row) => row[j]));
  return mul3(transposed, dirCam.map((d) => d * dist));
}

describe('接收点重建块：矩阵下标按 WGSL 列优先转写后与 f64 真值对账', () => {
  it.each([[250, 0.01], [1500, 0.05]])('%i m 处的相机相对位置误差 ≤ %s m（级联 0 / 1 的距离量级）', (distM, tolM) => {
    const W = 1280;
    const H = 720;
    const alt = 200 / EARTH_RADIUS_M;
    const up = [0.42, -0.71, 0.57];
    const un = Math.hypot(up[0], up[1], up[2]);
    const dir = up.map((c) => c / un);   // 相机正上方（径向）
    const east = [dir[1], -dir[0], 0];   // 水平切向：斜视，R 不是对称阵——转置写反会露馅
    const eye = dir.map((c) => c * (1 + alt));
    const target = [
      dir[0] * (1 + alt - 2e-5) + east[0] * 3e-4,
      dir[1] * (1 + alt - 2e-5) + east[1] * 3e-4,
      dir[2] * (1 + alt - 2e-5),
    ];
    // 相机 UBO 里的两段矩阵（列主序 Float32Array，与线上同构、同 f32 舍入）
    const proj = Matrix4.perspective(Math.PI / 3, W / H, Math.max(alt * 0.1, 3e-7), 0.002);
    const view = Matrix4.lookAt(
      new Cartesian3(eye[0], eye[1], eye[2]),
      new Cartesian3(target[0], target[1], target[2]),
      new Cartesian3(dir[0], dir[1], dir[2]),
    );
    // 像素中心射线上、视轴深度 = distM 的点（相机空间）
    const fragXY: [number, number] = [873.5, 211.5];
    const D = distM / EARTH_RADIUS_M;
    const pCam = [
      (fragXY[0] * 2 / W - 1) * D / proj.values[0],
      (1 - fragXY[1] * 2 / H) * D / proj.values[5],
      -D,
    ];
    // 它的深度（全矩阵投影 z/w，f32 量化 = 深度缓冲纹素）
    const clip = [0, 1, 2, 3].map((r) =>
      [0, 1, 2, 3].reduce((s, c) => s + proj.values[c * 4 + r] * (c < 3 ? pCam[c] : 1), 0));
    const depth = Math.fround(clip[2] / clip[3]);
    // 真值：p_world = R⁻¹·p_cam = Rᵀ·p_cam（R = viewMatrix 上左 3×3，正交）
    const R = [0, 1, 2].map((r) => [0, 1, 2].map((c) => view.values[c * 4 + r]));
    const truth = [0, 1, 2].map((i) => R[0][i] * pCam[0] + R[1][i] * pCam[1] + R[2][i] * pCam[2]);
    const block = receiverBlock(LIGHTING_SHADER_SHADOW);
    const size: [number, number] = [W, H];
    const got = evalRelEye(block, proj, view, fragXY, size, depth);
    const errM = Math.hypot(got[0] - truth[0], got[1] - truth[1], got[2] - truth[2]) * EARTH_RADIUS_M;
    expect(errM).toBeLessThan(tolM);
    // 反例：分子用设计稿 S3 字面的 projMatrix[2][3]（= proj[11] = −1）——算出的不是距离
    const wrong = evalRelEye(
      block.replace('camera.projMatrix[3][2]', 'camera.projMatrix[2][3]'), proj, view, fragXY, size, depth);
    const wrongM = Math.hypot(wrong[0] - truth[0], wrong[1] - truth[1], wrong[2] - truth[2]) * EARTH_RADIUS_M;
    expect(wrongM).toBeGreaterThan(1000);
  });
});
