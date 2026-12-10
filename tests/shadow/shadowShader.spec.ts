import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { GBUFFER_SHADER } from '../../src/shaders/GBufferShader';
import {
  LIGHTING_SHADER,
  LIGHTING_SHADER_SHADOW,
  LIGHTING_SHADER_SHADOW_CLOUD_HDR,
  LIGHTING_SHADER_SHADOW_HDR,
} from '../../src/shaders/LightingShader';
import { SHADOW_DEPTH_SHADER, SHADOW_RECEIVER_MODULE } from '../../src/shaders/ShadowShader';
import {
  SHADOW_RECEIVER_OFFSETS,
  SHADOW_RECEIVER_UBO_SIZE,
  SHADOW_VIEW_UBO_SIZE,
} from '../../src/shadow/ShadowMap';
import {
  SHADOW_BLOCKER_TAPS,
  SHADOW_CASCADE_BLEND_FRACTION,
  SHADOW_PCF_TAPS,
  SHADOW_SLOPE_TAN_CLAMP,
  cssmIgn,
  cssmVogelOffset,
} from '../../src/shadow/shadowMath';
import { SHADOW_GROUND_BIAS_WGSL } from '../../src/shadow/shadowGroundBias';
import {
  LAYOUT_RULES,
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  layoutStruct,
  reconcileOffsets,
  ruleSensitivity,
  structDef,
} from '../shaders/wgslUniformLayout';

/**
 * shadowShader.spec — 第③波阴影着色器的文本守卫（设计稿 wave3-shadow.md 的 T5）。
 *
 * 大白话：node 里跑不了 GPU，着色器只能当字符串检查。这里钉住三件事：caster 着色器真的
 * 带上了三条裁剪路径（此前带 origin 的图元根本不投影）、两块 uniform 的布局与 CPU 偏移表
 * 逐成员对得上（错位 = 整片阴影跑偏）、接收模块的精确路径 / PCSS 的关键算式与常量没有被
 * 改坏。真机层面的验证（真值 / 冒烟）由独立检查 agent 负责。
 */

/** 取出 `struct 名 { ... }` 的整段文本（含换行与注释）。 */
function structText(wgsl: string, name: string): string {
  const m = new RegExp(`struct ${name} \\{[\\s\\S]*?\\n\\}`).exec(wgsl);
  if (!m) throw new Error(`这段 WGSL 里没有 struct ${name}`);
  return m[0];
}

const count = (text: string, needle: string): number => text.split(needle).length - 1;

/** 取出顶层 `fn 名(...) -> ... {` 到它的收尾 `}` 之间的函数体（不含收尾的 }）。 */
function fnBody(wgsl: string, name: string): string {
  const open = wgsl.indexOf('{', wgsl.indexOf(`\nfn ${name}(`));
  if (open < 0) throw new Error(`这段 WGSL 里没有函数 ${name}`);
  const end = wgsl.indexOf('\n}\n', open);
  if (end < 0) throw new Error(`函数 ${name} 没有顶层收尾的 }`);
  return wgsl.slice(open + 1, end);
}

describe('T5 caster 着色器 SHADOW_DEPTH_SHADER', () => {
  it('入口 IO 属性齐全：@vertex + @location(0) 入参 + @builtin(position) 返回值', () => {
    expect(SHADOW_DEPTH_SHADER).toContain('@vertex\nfn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32>');
  });

  it('ModelUniforms 与 GBufferShader 的那一段逐字相同（含注释）——组 1 才能共用模型 bind group', () => {
    expect(structText(SHADOW_DEPTH_SHADER, 'ModelUniforms')).toBe(structText(GBUFFER_SHADER, 'ModelUniforms'));
    // 四个成员都在：此前只声明了前 128 B，originHi / originLo 根本读不到
    for (const member of ['modelMatrix', 'normalMatrix', 'originHi', 'originLo']) {
      expect(structText(SHADOW_DEPTH_SHADER, 'ModelUniforms')).toContain(member);
    }
  });

  it('ShadowView 三字段 96 B：lightRotProj @0、centerHi @64、centerLo @80（两种对齐规则下相同）', () => {
    const defs = collectWgslDefs(blankWgslComments(SHADOW_DEPTH_SHADER));
    const def = structDef(defs, 'ShadowView');
    for (const rule of LAYOUT_RULES) {
      const layout = layoutStruct(def, defs, rule);
      expect(layout.offsets).toEqual({ lightRotProj: 0, centerHi: 64, centerLo: 80 });
      expect(layout.size).toBe(SHADOW_VIEW_UBO_SIZE);
    }
    expect(SHADOW_VIEW_UBO_SIZE).toBe(96);
    expect(isRuleSensitive(ruleSensitivity(def, defs))).toBe(false);
    // 组 0 绑定的类型就是 ShadowView
    expect(SHADOW_DEPTH_SHADER).toContain('@group(0) @binding(0) var<uniform> shadowView : ShadowView;');
  });

  it('三条裁剪路径与 GBufferShader.vs_main 同式：矩阵 RTC / origin RTC / 世界坐标，都减级联中心再乘无平移矩阵', () => {
    const body = SHADOW_DEPTH_SHADER;
    expect(body).toContain('if (model.originHi.w > 1.5) {');
    expect(body).toContain('} else if (model.originHi.w > 0.5) {');
    // 矩阵 RTC：3×3 × 局部坐标 + originLo + (originHi − centerHi) − centerLo
    expect(body).toContain('let pRelCenter = local + model.originLo.xyz');
    expect(body).toContain('+ (model.originHi.xyz - shadowView.centerHi.xyz)');
    expect(body).toContain('- shadowView.centerLo.xyz;');
    // origin RTC：position + (originHi − centerHi) + (originLo − centerLo)
    expect(body).toContain('let dHi = model.originHi.xyz - shadowView.centerHi.xyz;');
    expect(body).toContain('let dLo = model.originLo.xyz - shadowView.centerLo.xyz;');
    expect(body).toContain('let pRelCenter = position + dHi + dLo;');
    // 世界坐标：modelMatrix × (p, 1) 再减中心
    expect(body).toContain('let worldPos4 = model.modelMatrix * vec4<f32>(position, 1.0);');
    expect(body).toContain('let pRelCenter = worldPos4.xyz - shadowView.centerHi.xyz - shadowView.centerLo.xyz;');
    // 三条路径各返回一次「无平移矩阵 × (rel, 1)」；旧的绝对坐标矩阵已不存在
    expect(count(body, 'return shadowView.lightRotProj * vec4<f32>(pRelCenter, 1.0);')).toBe(3);
    expect(body).not.toContain('lightViewProj');
    expect(body).not.toContain('cascadeMatrix');
  });
});

describe('T5 接收模块 SHADOW_RECEIVER_MODULE', () => {
  it('签名 (px, relEye, normal, viewDist)；单个级联的精确路径在 cssmCascadeFactor 里读 cascadeRotProj / camToCenter / zRanges，不读旧的 cascadeMatrix', () => {
    const m = SHADOW_RECEIVER_MODULE;
    const body = fnBody(m, 'cssmCascadeFactor');
    expect(m).toContain('fn cssmShadowFactor(px: vec2<f32>, relEye: vec3<f32>, normal: vec3<f32>, viewDist: f32) -> f32');
    // 逐级联的评估（位置 → 光源 uv / 参考深度）整段在 cssmCascadeFactor 里；外层 cssmShadowFactor 不再直接做
    expect(body).toContain('let relC = relEye + shadow.camToCenter[ci].xyz;');
    expect(body).toContain('let offsetPos = relC + normal * (texelW * shadow.params.z);');
    expect(body).toContain('let lp   = shadow.cascadeRotProj[ci] * vec4<f32>(offsetPos, 1.0);');
    // 深度偏置合计 biasM（米）= 恒定偏置 + 斜率项，再 米 ÷（归一化 zRange × EARTH_SCALE）。写成
    // params2.w / zRange（米 ÷ 归一化）会让参考深度变成约 −485 → 全画面无阴影（2026-12-10 真机
    // 首冒烟；node 单测当时没抓到）；refDepth 也必须经过 biasM——3×3 PCF 档与 PCSS 档都要吃到斜率项
    expect(body).toContain('let biasM    = shadow.params2.w + texelM * shadow.camToCenter[ci].w * tanTheta;');
    expect(body).toContain('let refDepth = proj.z - biasM / (zRange * shadow.zRanges.w);');
    expect(m).not.toContain('shadow.params2.w / zRange;');
    expect(m).not.toMatch(/refDepth = proj\.z - shadow\.params2\.w/);
    // texelM 在 refDepth 之前算好（原先在 PCSS 段才算），且只定义一次
    const texelMAt = body.indexOf('let texelM = texelW * shadow.zRanges.w;');
    const refDepthAt = body.indexOf('let refDepth = proj.z - biasM');
    expect(texelMAt).toBeGreaterThanOrEqual(0);
    expect(texelMAt).toBeLessThan(refDepthAt);
    expect(count(m, 'let texelM =')).toBe(1);
    expect(body).toContain('let texelM = texelW * shadow.zRanges.w;');
    expect(m).not.toMatch(/shadow\.cascadeMatrix/);
    expect(m).not.toContain('shadow.params.y'); // 旧的归一化 depthBias 只剩海面那份拷贝在读
    // 级联序号由参数给定：texelW / zRange 按 ci 选，级联 2 是最后一档
    expect(body).toContain('let texelW = select(');
    expect(body).toContain('let zRange = select(');
    expect(count(body, 'ci == 2')).toBe(2);
    // 外层只做「开关 → 选级联 → 过渡混合」，不再直接碰逐级联的矩阵 / 参考深度 / 采样
    const outer = fnBody(m, 'cssmShadowFactor');
    expect(outer).not.toContain('cascadeRotProj[ci]');
    expect(outer).not.toContain('refDepth');
    expect(outer).not.toContain('textureSampleCompareLevel');
    expect(outer).not.toContain('textureLoad');
  });

  it('场景深度纹素 gDepthShadow：带 CSSM 的变体里恰好声明一次、被读取；无阴影变体不声明', () => {
    // 声明归属（接收模块 or LightingShader）可以调整，这里只钉「有且只有一处」——两处都声明 =
    // 着色器创建即报 redefinition，都不声明 = unresolved；两种错 node 侧的其它守卫都抓不到。
    expect(SHADOW_RECEIVER_MODULE).toContain('gDepthShadow');
    for (const code of [LIGHTING_SHADER_SHADOW, LIGHTING_SHADER_SHADOW_HDR, LIGHTING_SHADER_SHADOW_CLOUD_HDR]) {
      expect(count(code, 'var gDepthShadow :'), '声明次数').toBe(1);
      expect(code).toContain('textureLoad(gDepthShadow,');
      expect(code).toContain('cssmShadowFactor(in.pos.xy, relEye, normal, viewDist)');
    }
    expect(count(LIGHTING_SHADER, 'gDepthShadow')).toBe(0);
  });

  it('ShadowUniforms 512 B：成员偏移 = SHADOW_RECEIVER_OFFSETS（两种对齐规则）、全 vec4 / mat4x4、大小 = 导出常量', () => {
    const defs = collectWgslDefs(blankWgslComments(SHADOW_RECEIVER_MODULE));
    const def = structDef(defs, 'ShadowUniforms');
    for (const rule of LAYOUT_RULES) {
      expect(reconcileOffsets(def, defs, SHADOW_RECEIVER_OFFSETS, SHADOW_RECEIVER_UBO_SIZE), rule).toEqual([]);
      expect(layoutStruct(def, defs, rule).size).toBe(SHADOW_RECEIVER_UBO_SIZE);
    }
    expect(SHADOW_RECEIVER_UBO_SIZE).toBe(512);
    expect(isRuleSensitive(ruleSensitivity(def, defs))).toBe(false);
    for (const member of def.members) {
      expect(/^(?:vec4|mat4x4)<f32>$|^array<mat4x4<f32>, 3>$|^array<vec4<f32>, 3>$/.test(member.typeText), member.name).toBe(true);
    }
    // 绑定：组 2 的 uniform / 深度数组纹理 / 比较采样器
    expect(SHADOW_RECEIVER_MODULE).toContain('@group(2) @binding(0) var<uniform> shadow     : ShadowUniforms;');
    expect(SHADOW_RECEIVER_MODULE).toContain('@group(2) @binding(1) var           shadowTex : texture_depth_2d_array;');
    expect(SHADOW_RECEIVER_MODULE).toContain('@group(2) @binding(2) var           shadowCmp : sampler_comparison;');
  });

  it('zRanges 的单位口径：xyz 归一化、w = EARTH_SCALE（米 / 归一化）——布局注释与带单位的三处算式都按它写', () => {
    const m = SHADOW_RECEIVER_MODULE;
    expect(m).toMatch(/zRanges\s*:\s*vec4<f32>\s*\/\/ @496\s+xyz = 每级联 zFar−zNear（归一化），/);
    expect(m).toMatch(/\/\/\s+w = EARTH_SCALE（米 \/ 归一化；归一化 × w = 米）/);
    // 带单位的三处：纹素米数 = 归一化纹素 × EARTH_SCALE；遮挡体距离 = 深度差 × 归一化跨度 ×
    // EARTH_SCALE（米）；采样半径 = 米 ÷（米 × mapSize）（uv，无量纲）
    expect(m).toContain('let texelM = texelW * shadow.zRanges.w;');
    expect(m).toContain('let dSepM = (refDepth - avgBlocker) * zRange * shadow.zRanges.w;');
    expect(m).toContain('radiusUV = penumbraM / (texelM * mapSize);');
    // params2.w 是米：偏置这一项必须同时乘 zRange（归一化）与 zRanges.w
    expect(m).toContain('w=depthBiasMeters(米)');
  });

  it('斜率缩放偏置：lightZ 取 cascadeRotProj 第 3 行（[列][2]）、N·L、tanθ 夹到 8（第 2 轮修复 A）、斜率项 = 纹素米数 × camToCenter[ci].w × tanθ', () => {
    const m = SHADOW_RECEIVER_MODULE;
    const body = fnBody(m, 'cssmCascadeFactor');
    // cascadeRotProj = 正交 × 旋转：第 3 行 = z 基（光传播方向）/ 归一化跨度——列主序的 values[2] / [6] / [10]
    expect(m).toContain('let lightZ = normalize(vec3<f32>(shadow.cascadeRotProj[ci][0][2], shadow.cascadeRotProj[ci][1][2], shadow.cascadeRotProj[ci][2][2]));');
    expect(body).toContain('let NdotL  = max(dot(normal, -lightZ), 0.0);');
    // 第 2 轮修复 A：tanθ 夹取 3 → 8（WGSL 字面量与 TS 导出 SHADOW_SLOPE_TAN_CLAMP 同值）。旧值 3 只覆盖
    // 到约 18° 太阳高度角：10° 时 tanθ = 5.67 被夹到 3，偏置 0.52 m < 双线性 PCF 需要的 0.88 m →
    // 开阔地面出可见度 0.79–0.89 的条纹。8 覆盖到约 7°（N·L ≥ 0.125）。
    expect(SHADOW_SLOPE_TAN_CLAMP).toBe(8);
    expect(body).toContain(`let tanTheta = min(sqrt(max(1.0 - NdotL * NdotL, 0.0)) / max(NdotL, 0.1), ${SHADOW_SLOPE_TAN_CLAMP.toFixed(1)});`);
    expect(body).not.toContain(', 3.0)'); // 旧的夹取行不许回来
    expect(m).not.toContain(', 3.0)');
    expect(body).toContain('texelM * shadow.camToCenter[ci].w * tanTheta');
    // 布局注释写明 camToCenter.w 的含义（三个级联同值）
    expect(m).toMatch(/w = slopeBiasTexels（斜率偏置，三个级联同值）/);
  });

  it('PCSS：级联 0 / 1 搜遮挡体（textureLoad）、无遮挡体退回中心比较（不再判全亮）、半影夹在 [1 纹素, maxRadius 纹素]；循环上界 = TS 导出的采样数', () => {
    // PCSS 段整段在单级联评估 cssmCascadeFactor 里（外层只做过渡混合），所以钉在它的函数体上
    const m = fnBody(SHADOW_RECEIVER_MODULE, 'cssmCascadeFactor');
    expect(m).toContain('textureLoad(shadowTex, tc, ci, 0)');
    expect(m).toContain('if (ci < 2) {');
    // 第 4 轮 E：没搜到遮挡体不再直接返回 1.0（影边 / 影尖处 12 个搜索点可能全落在亮纹素上 → 250 m
    // 级联边界行的孤立全亮像素），退回接收点中心的单次比较采样——与 PCF 用同一组 uv / ci / refDepth。
    // TS 侧同语义：pcssVisibility 无遮挡体时 fallback = 'center-compare'。
    expect(m).toContain('if (blockCount == 0) { return textureSampleCompareLevel(shadowTex, shadowCmp, uv, ci, refDepth); }');
    expect(m).not.toContain('if (blockCount == 0) { return 1.0; }');
    expect(SHADOW_RECEIVER_MODULE).not.toContain('blockCount == 0) { return 1.0;');
    expect(count(m, 'textureSampleCompareLevel(shadowTex, shadowCmp, uv, ci, refDepth)')).toBe(1);
    // 早退在「求平均遮挡体深度」之前（blockCount = 0 时不能去除它）
    expect(m.indexOf('if (blockCount == 0) {')).toBeLessThan(m.indexOf('let avgBlocker ='));
    // pcf3x3 档路径不变：滤波档判定在 PCSS 段之前，直接走 3×3 PCF
    expect(m.indexOf('if (shadow.params2.x < 0.5) {')).toBeLessThan(m.indexOf('if (ci < 2) {'));
    expect(m).toContain('let dSepM = (refDepth - avgBlocker) * zRange * shadow.zRanges.w;');
    expect(m).toContain('let penumbraM = clamp(shadow.params2.y * dSepM, texelM, maxRadius * texelM);');
    expect(m).toContain('radiusUV = penumbraM / (texelM * mapSize);');
    expect(m).toContain('var radiusUV = 3.0 / mapSize;'); // 级联 2：固定 3 纹素半径
    expect(m).toContain('if (radiusUV <= 1.2 / mapSize) {');
    // 滤波档：0 = 3×3 PCF，否则 PCSS
    expect(m).toContain('if (shadow.params2.x < 0.5) {');
    expect(m).toContain('return cssmPcf3x3(uv, ci, refDepth);');
    // 循环上界是字面量，且与 TS 导出同值
    expect(m).toContain(`for (var i: i32 = 0; i < ${SHADOW_BLOCKER_TAPS}; i = i + 1) {`);
    expect(m).toContain(`for (var i: i32 = 0; i < ${SHADOW_PCF_TAPS}; i = i + 1) {`);
    expect(count(m, 'for (var i: i32 = 0; i <')).toBe(2);
    expect(SHADOW_BLOCKER_TAPS).toBe(12);
    expect(SHADOW_PCF_TAPS).toBe(22);
  });

  it('级联过渡混合（第 2 轮修复 B）：外层按视距 smoothstep 混合本级联与下一级联，带 = 该级联跨度 × cssmBlendFraction', () => {
    const m = SHADOW_RECEIVER_MODULE;
    const outer = fnBody(m, 'cssmShadowFactor');
    // 常量：WGSL 字面量与 TS 导出同值
    expect(SHADOW_CASCADE_BLEND_FRACTION).toBe(0.1);
    expect(m).toContain(`const cssmBlendFraction: f32 = ${SHADOW_CASCADE_BLEND_FRACTION};`);
    // 两个早退仍在外层（关 / 超出覆盖范围 → 全亮，一次采样都不做）
    expect(outer.indexOf('if (shadow.params.x < 0.5) { return 1.0; }')).toBeGreaterThanOrEqual(0);
    expect(count(m, 'cssmSelectCascade(viewDist)')).toBe(1);
    expect(outer.indexOf('if (ci < 0) { return 1.0; }')).toBeGreaterThan(outer.indexOf('cssmSelectCascade(viewDist)'));
    // 远 / 近边界（级联 0 从 0 起）与过渡带 [farEnd − band, farEnd]
    expect(outer).toContain('let farEnd  = select(select(shadow.splitEnds.x, shadow.splitEnds.y, ci == 1), shadow.splitEnds.z, ci == 2);');
    expect(outer).toContain('let nearEnd = select(select(0.0, shadow.splitEnds.x, ci == 1), shadow.splitEnds.y, ci == 2);');
    expect(outer).toContain('let band = (farEnd - nearEnd) * cssmBlendFraction;');
    expect(outer).toContain('let t = clamp((viewDist - (farEnd - band)) / max(band, 1e-12), 0.0, 1.0);');
    expect(outer).toContain('let w = t * t * (3.0 - 2.0 * t);');
    // 本级联恒评估；带内（w > 0）再评估下一级联；最后一个级联淡出到全亮；按 w 混合
    expect(outer).toContain('let f0 = cssmCascadeFactor(ci, px, relEye, normal);');
    expect(outer).toContain('var f1 = f0;');
    expect(outer).toContain('if (w > 0.0) {');
    expect(outer).toContain('if (ci == 2) {\n      f1 = 1.0;');
    expect(outer).toContain('f1 = cssmCascadeFactor(ci + 1, px, relEye, normal);');
    expect(outer).toContain('return mix(f0, f1, w);');
    expect(count(m, 'cssmCascadeFactor(ci + 1,')).toBe(1);
    expect(outer.indexOf('cssmCascadeFactor(ci + 1,')).toBeGreaterThan(outer.indexOf('if (w > 0.0) {'));
    // ci = 2 走 f1 = 1.0 的分支，不会以下标 3 去读长度为 3 的数组（下一级联的调用只在 else 里）
    expect(outer.indexOf('cssmCascadeFactor(ci + 1,')).toBeGreaterThan(outer.indexOf('if (ci == 2) {'));
    expect(m).not.toMatch(/cascadeRotProj\[3\]|camToCenter\[3\]|splitEnds\[[3-9]\]/);
  });

  it('Vogel 盘 / IGN 的 WGSL 算式与常量，和 TS 导出 cssmVogelOffset / cssmIgn 同式', () => {
    const m = SHADOW_RECEIVER_MODULE;
    expect(m).toContain('fn cssmIgn(px: vec2<f32>) -> f32 {');
    expect(m).toContain('return fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));');
    expect(m).toContain('fn cssmVogel(i: i32, n: i32, rot: f32) -> vec2<f32> {');
    expect(m).toContain('let r = sqrt((f32(i) + 0.5) / f32(n));');
    expect(m).toContain('let theta = f32(i) * 2.39996323 + rot;');
    expect(m).toContain('return vec2<f32>(cos(theta), sin(theta)) * r;');
    // TS 侧同样的常数（黄金角 / IGN）：WGSL 字面量改了而 TS 没改，下面两条就会对不上
    expect(cssmVogelOffset(3, SHADOW_PCF_TAPS, 0)[0]).toBeCloseTo(Math.sqrt(3.5 / SHADOW_PCF_TAPS) * Math.cos(3 * 2.39996323), 15);
    expect(cssmIgn(12.5, 7.5)).toBeCloseTo(52.9829189 * (0.06711056 * 12.5 + 0.00583715 * 7.5) % 1, 15);
  });

  it('地表深度偏置（第③波第 3 轮末版 = 闭式精确反解）：接收模块原样并入 SHADOW_GROUND_BIAS_WGSL，声明先于 fs_main 的调用', () => {
    const m = SHADOW_RECEIVER_MODULE;
    // 整段原样并入：编码常量 / 写端 gbufGroundBiasW / 读端 cssmUndoGroundBias 的唯一事实来源是
    // src/shadow/shadowGroundBias.ts（写端函数在这里未被调用，WGSL 允许）
    expect(m).toContain(SHADOW_GROUND_BIAS_WGSL);
    expect(count(m, 'fn gbufGroundBiasW(')).toBe(1);
    expect(count(m, 'fn cssmUndoGroundBias(')).toBe(1);
    expect(m).toContain('fn cssmUndoGroundBias(viewDepthBiased: f32, w: f32, near: f32, far: f32) -> f32 {');
    // 编码被钳位的像素（w 恰为钳位值）走名义反解：两条辅助函数都在片段里
    expect(m).toContain('fn cssmGroundBiasStd(near: f32, far: f32, viewDepth: f32) -> f32 {');
    expect(m).toContain('fn cssmUndoGroundBiasNominal(viewDepthBiased: f32, near: f32, far: f32) -> f32 {');
    expect(count(m, 'const cssmGroundBiasWClampMax')).toBe(1);
    for (const name of ['cssmGroundBiasWBase', 'cssmGroundBiasWScale', 'cssmGroundBiasWClamp', 'cssmGroundBiasWClampMax', 'cssmGroundBiasFlagMax']) {
      expect(count(m, `const ${name}:`), name).toBe(1);      // 带冒号：WClamp 与 WClampMax 不互相误计
    }
    // 前两版的东西都已删除：名义偏置量的两步迭代 / 距离差阈值 / 残余兜底 / 采纳保险
    for (const gone of ['cssmGroundBiasDetectDist', 'cssmGroundBiasResidual', 'acceptGroundBiasCorrection']) {
      expect(m, gone).not.toContain(gone);
    }
    // 不把图元着色器那一段（GROUND_DEPTH_BIAS_WGSL：含 groundDepthBiasClip 与全大写常量名）整段带进来
    expect(blankWgslComments(m)).not.toContain('fn groundDepthBiasClip(');
    expect(m).not.toContain('GROUND_DEPTH_BIAS_WGSL');
    for (const code of [LIGHTING_SHADER_SHADOW, LIGHTING_SHADER_SHADOW_CLOUD_HDR]) {
      // 调用方是 fs_main 里的 LOOP_SHADOWED：WGSL 要求声明先于使用
      const use = code.indexOf('viewDepthS = cssmUndoGroundBias(distS, worldS4.w, camera.nearFar.x, camera.nearFar.y);');
      expect(use, 'LOOP_SHADOWED 调用 cssmUndoGroundBias').toBeGreaterThan(0);
      expect(code.indexOf('fn cssmUndoGroundBias(')).toBeLessThan(use);
      expect(code.indexOf('const cssmGroundBiasFlagMax')).toBeLessThan(code.indexOf('if (worldS4.w < cssmGroundBiasFlagMax) {'));
      expect(count(code, 'fn cssmUndoGroundBias(')).toBe(1);
      expect(count(code, 'fn gbufGroundBiasW(')).toBe(1);
    }
  });

  it('评审 I-2：接收模块的关键行按「去首尾空白后的整行」钉住（遮挡体判定 / 两处求平均 / 出界判定 / uv 翻转）', () => {
    const lines = new Set(SHADOW_RECEIVER_MODULE.split('\n').map((line) => line.trim()));
    for (const line of [
      'if (d < refDepth) {',                                     // 遮挡体 = 深度严格小于参考深度的采样
      `return sum / ${SHADOW_PCF_TAPS}.0;`,                      // PCSS 的 PCF：22 点求平均
      'return sum / 9.0;',                                       // 3×3 PCF：9 点求平均
      'if (proj.x < -1.0 || proj.x > 1.0 || proj.y < -1.0 || proj.y > 1.0 || proj.z < 0.0 || proj.z >= 1.0) {', // 出界 = 无阴影
      'let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - 0.5 * proj.y);', // NDC → uv：x 半程平移、y 翻转
    ]) {
      expect(lines.has(line), `接收模块里没有整行「${line}」`).toBe(true);
    }
  });

  it('比较采样器的说明与实现一致：createSampler({ compare: \'less\' }) 没给过滤方式（WebGPU 缺省 nearest，每次比较只有 0 / 1）', () => {
    const shadowMapSrc = readFileSync(join(__dirname, '../../src/shadow/ShadowMap.ts'), 'utf8');
    // 采样器本身不动（改成 linear 过滤是后续项：会改变全部偏置调参）；这里只钉「没给过滤方式」
    expect(shadowMapSrc).toContain("this._comparisonSampler = this._context.createSampler({ compare: 'less' });");
    expect(shadowMapSrc).not.toMatch(/createSampler\(\{ compare: 'less'[^}]*Filter/);
    // 措辞：不再写「双线性 PCF / 硬件双线性比较采样器」
    expect(SHADOW_RECEIVER_MODULE).not.toContain('双线性 PCF');
    expect(readFileSync(join(__dirname, '../../src/shadow/shadowMath.ts'), 'utf8')).not.toContain('双线性 PCF');
    expect(SHADOW_RECEIVER_MODULE).toMatch(/比较采样器是 nearest 过滤/);
    expect(shadowMapSrc).toMatch(/WebGPU 缺省\s+\* nearest/);
  });

  it('模块里不写 WGSL 保留字标识符，也没有大写的未定义常量（注入后由全仓守卫再扫一遍）', () => {
    const code = blankWgslComments(SHADOW_RECEIVER_MODULE) + blankWgslComments(SHADOW_DEPTH_SHADER);
    const reserved = new Set(['in', 'out', 'ref', 'target', 'filter', 'self', 'set', 'type', 'match', 'patch', 'pass']);
    for (const m of code.matchAll(/\b(?:let|var|const|fn|struct)\s+([A-Za-z_]\w*)/g)) {
      expect(reserved.has(m[1]), `声明 "${m[1]}" 是 WGSL 保留字`).toBe(false);
    }
    expect(code).not.toMatch(/\b[A-Z][A-Z0-9_]{1,}\b/); // 注释剥掉后不该剩全大写标识符
  });
});
