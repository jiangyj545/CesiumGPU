import { describe, expect, it } from 'vitest';
import { join } from 'node:path';
import { CAMERA_UBO_OFFSETS, CAMERA_UBO_SIZE } from '../../src/renderer/CameraUniforms';
import { GBUFFER_SHADER } from '../../src/shaders/GBufferShader';
import { PICK_SHADER } from '../../src/shaders/PickShader';
import { TRANSPARENT_ACCUMULATION_SHADER } from '../../src/shaders/TransparentShader';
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
  structDef,
  type RawStruct,
  type StructLayout,
  type UniformScan,
} from './wgslUniformLayout';

/**
 * 相机 UBO 的 WGSL struct 布局守卫（2026-11-24 Chrome 升级后模型整片消失回归）。
 *
 * 背景 bug（真机 157.0.8103.80 GPU 回读实锤）：CPU 按 `nearFar @224 →
 * viewRotProj @240 / camHi @304 / camLo @320` 写相机 UBO（CameraUniforms.ts），
 * shader 侧靠 WGSL 隐式对齐凑出同一偏移——依赖「uniform 存储 vec2 按 16 B
 * 对齐」这条规则。该规则随浏览器版本漂移：本机 Chrome 157.0.8103.80（2026-11-20
 * 安装）实测 vec2 按 8 B 自然对齐，
 * nearFar 落到 @216、RTC 尾段整体前移 16 B。GBufferShader 的 flag=1/2 RTC 分支
 * 把 [nearFar | viewRotProj 前三列] 当 viewRotProj、把 proj 第 4 列当 camHi，
 * 相对相机坐标算成垃圾 → Model（transSplit）/ 带 origin 图元全部不可见；legacy
 * 路径不读尾段所以地球影像照常。
 *
 * 本 spec 用 tests/shaders/wgslUniformLayout.ts 的布局计算器，在「vec2 对齐 16
 * （旧版 Chrome）」与「vec2 对齐 8（Chrome 157.0.8103.80 实测，现行规范）」两种
 * 规则下求每份 `struct CameraUniforms` 的成员偏移：全部 13 份副本声明的每个成员
 * 都必须等于 CAMERA_UBO_OFFSETS（钉法：nearFar 显式 `@align(16)`），struct 大小
 * 不超过 CAMERA_UBO_SIZE。2026-11-25 起不再按「读没读 RTC 尾段」区别对待——
 * 不读尾段的 11 份副本也钉住了；按「读没读」区分的断言会随改动悄悄失效。
 *
 * 2026-11-27：TransparentShader 也读 RTC 尾段了——三个图元着色器（GBuffer / Pick /
 * Transparent）的世界坐标图元（flag=0：影像瓦片 / 地形瓦片 / 实体线面）裁剪从
 * `viewProjMatrix × worldPos`（f32 大数相乘相消 → 米级深度噪声）改成相机相对精度
 * 路径 `viewRotProj × (worldPos − camHi − camLo)`。本 spec 另钉两件事：
 * TransparentShader 的 struct 声明全部 9 个成员（240 → 336 B）；三个着色器的
 * flag=0 分支同式，且不再读 `camera.viewProjMatrix`（成员留在 struct 里当占位）。
 * 尾段的写入方对账见 tests/scene/transparentCameraRtcTail.spec.ts。
 */

const SRC_ROOT = join(__dirname, '../../src');

/** 规范成员顺序与 CPU 偏移（CameraUniforms.ts 单一来源）。 */
const CANONICAL: ReadonlyArray<readonly [string, number]> = [
  ['viewMatrix', CAMERA_UBO_OFFSETS.view],
  ['projMatrix', CAMERA_UBO_OFFSETS.proj],
  ['viewProjMatrix', CAMERA_UBO_OFFSETS.viewProj],
  ['cameraPosition', CAMERA_UBO_OFFSETS.position],
  ['viewportSize', CAMERA_UBO_OFFSETS.viewportSize],
  ['nearFar', CAMERA_UBO_OFFSETS.nearFar],
  ['viewRotProj', CAMERA_UBO_OFFSETS.viewRotProj],
  ['camHi', CAMERA_UBO_OFFSETS.camHi],
  ['camLo', CAMERA_UBO_OFFSETS.camLo],
];

const CANONICAL_NAMES = CANONICAL.map(([name]) => name);

/** RTC 尾段成员：只有声明全 9 个成员的副本才有得读。 */
const RTC_TAIL: readonly string[] = ['viewRotProj', 'camHi', 'camLo'];

let scanCache: UniformScan | null = null;

/** 全仓通扫（本文件内只跑一次；失败即抛，由用例报出）。 */
function scan(): UniformScan {
  if (!scanCache) scanCache = scanUniformBindings(SRC_ROOT);
  return scanCache;
}

/** 副本里已声明的成员与 CPU 偏移的差异（空 = 一致）；未声明的规范成员不参与。 */
function declaredDiff(layout: StructLayout): string[] {
  return CANONICAL
    .filter(([name]) => Object.prototype.hasOwnProperty.call(layout.offsets, name))
    .filter(([name, cpu]) => layout.offsets[name] !== cpu)
    .map(([name, cpu]) => `${name}: shader @${layout.offsets[name]} ≠ CPU @${cpu}`);
}

const declaredNames = (def: RawStruct): string[] => def.members.map((m) => m.name);

/** 声明的成员必须是规范顺序的前缀（不读尾段的 shader 只声明前 6 个）。 */
function isCanonicalPrefix(names: readonly string[]): boolean {
  return names.length >= 1 && names.length <= CANONICAL.length
    && names.every((n, i) => n === CANONICAL_NAMES[i]);
}

const readsRtcTail = (readMembers: readonly string[]): boolean => readMembers.some((n) => RTC_TAIL.includes(n));

describe('相机 UBO WGSL struct 布局：两种 vec2 对齐规则下都必须与 CPU 偏移一致', () => {
  it('GBufferShader（RTC flag=1/2 消费方）两种规则下全部成员偏移 = CAMERA_UBO_OFFSETS', () => {
    const defs = collectWgslDefs(blankWgslComments(GBUFFER_SHADER));
    const def = structDef(defs, 'CameraUniforms');
    expect(declaredNames(def)).toEqual(CANONICAL_NAMES);
    for (const rule of LAYOUT_RULES) {
      const layout = layoutStruct(def, defs, rule);
      expect(declaredDiff(layout), `${RULE_LABEL[rule]} 规则下 GBufferShader 偏移错位`).toEqual([]);
    }
  });

  it('PickShader（拾取 RTC 消费方）两种规则下全部成员偏移 = CAMERA_UBO_OFFSETS', () => {
    const defs = collectWgslDefs(blankWgslComments(PICK_SHADER));
    const def = structDef(defs, 'CameraUniforms');
    expect(declaredNames(def)).toEqual(CANONICAL_NAMES);
    for (const rule of LAYOUT_RULES) {
      const layout = layoutStruct(def, defs, rule);
      expect(declaredDiff(layout), `${RULE_LABEL[rule]} 规则下 PickShader 偏移错位`).toEqual([]);
    }
  });

  it('TransparentShader（世界坐标图元 RTC 消费方，2026-11-27 起）两种规则下全部成员偏移 = CAMERA_UBO_OFFSETS，大小 336、不随规则变', () => {
    const defs = collectWgslDefs(blankWgslComments(TRANSPARENT_ACCUMULATION_SHADER));
    const def = structDef(defs, 'CameraUniforms');
    // 旧版只声明前 6 个成员（240 B）：不读尾段，尾段缺失也不报错——正是漏写的温床
    expect(declaredNames(def)).toEqual(CANONICAL_NAMES);
    for (const rule of LAYOUT_RULES) {
      const layout = layoutStruct(def, defs, rule);
      expect(declaredDiff(layout), `${RULE_LABEL[rule]} 规则下 TransparentShader 偏移错位`).toEqual([]);
      // 起点钉在 nearFar @224、mat4x4 对齐 16 → viewRotProj @240 → camHi @304 → camLo @320
      expect(layout.offsets, `${RULE_LABEL[rule]} 规则下 TransparentShader 成员偏移`)
        .toEqual({ viewMatrix: 0, projMatrix: 64, viewProjMatrix: 128, cameraPosition: 192, viewportSize: 208, nearFar: 224, viewRotProj: 240, camHi: 304, camLo: 320 });
      expect(layout.size, `${RULE_LABEL[rule]} 规则下 TransparentShader CameraUniforms 大小`).toBe(CAMERA_UBO_SIZE);
    }
    expect(isRuleSensitive(ruleSensitivity(def, defs))).toBe(false);
  });

  it('全部 CameraUniforms 副本（13 份）：声明的成员是规范顺序的前缀，两种规则下偏移都 = CAMERA_UBO_OFFSETS，大小 ≤ CAMERA_UBO_SIZE', () => {
    const copies = scan().bindings.filter((b) => b.typeName === 'CameraUniforms');
    expect(copies.length, 'CameraUniforms 副本数（G-Buffer / Pick + 11 份特效与背景 shader）').toBeGreaterThanOrEqual(13);

    const problems: string[] = [];
    for (const b of copies) {
      const at = `${b.file}:${b.line}（${b.owner}）`;
      const names = declaredNames(b.def);
      if (!isCanonicalPrefix(names)) {
        problems.push(`${at}: 声明的成员不是规范顺序的前缀：${names.join(', ')}`);
        continue;
      }
      for (const rule of LAYOUT_RULES) {
        const layout = b.sensitivity.layouts[rule];
        const diff = declaredDiff(layout);
        if (diff.length) problems.push(`${at} ${RULE_LABEL[rule]}：${diff.join('; ')}`);
        if (layout.size > CAMERA_UBO_SIZE) {
          problems.push(`${at} ${RULE_LABEL[rule]}：struct 大小 ${layout.size} > CAMERA_UBO_SIZE ${CAMERA_UBO_SIZE}`);
        }
      }
      // 读 RTC 尾段的副本必须把尾段成员声明全（否则 shader 根本编不过）
      if (readsRtcTail(b.readMembers) && names.length !== CANONICAL.length) {
        problems.push(`${at}: 读取 RTC 尾段却只声明了 ${names.length} 个成员`);
      }
    }
    expect(problems, `相机 UBO 布局随浏览器对齐规则漂移（nearFar 须钉 @align(16)）：\n${problems.join('\n')}`).toEqual([]);

    // 至少 G-Buffer / Pick / Transparent 三个 shader 读取 RTC 尾段，且都声明全部 9 个成员
    // （TransparentShader 2026-11-27 起：世界坐标图元的相机相对精度裁剪路径）
    const tailReaders = copies.filter((b) => readsRtcTail(b.readMembers));
    const tailReaderFiles = tailReaders.map((b) => b.file);
    expect(tailReaderFiles).toContain('shaders/GBufferShader.ts');
    expect(tailReaderFiles).toContain('shaders/PickShader.ts');
    expect(tailReaderFiles).toContain('shaders/TransparentShader.ts');
    for (const b of tailReaders) {
      expect(declaredNames(b.def), b.file).toEqual(CANONICAL_NAMES);
    }
  });

  it('守卫自检：复现 2026-11-24 缺陷——vec2 不钉 @align(16) 时 Chrome 157.0.8103.80 规则下尾段前移 16B', () => {
    const buggy = [
      'struct CameraUniforms {',
      '  viewMatrix      : mat4x4<f32>,',
      '  projMatrix      : mat4x4<f32>,',
      '  viewProjMatrix  : mat4x4<f32>,',
      '  cameraPosition  : vec4<f32>,',
      '  viewportSize    : vec2<f32>,',
      '  nearFar         : vec2<f32>,   // @224',
      '  viewRotProj     : mat4x4<f32>, // @240',
      '  camHi           : vec4<f32>,   // @304',
      '  camLo           : vec4<f32>,   // @320',
      '}',
    ].join('\n');
    const defs = collectWgslDefs(blankWgslComments(buggy));
    const sens = ruleSensitivity(structDef(defs, 'CameraUniforms'), defs);
    expect(declaredDiff(sens.layouts.legacy)).toEqual([]); // 旧规则下碰巧正确（= 当年实机能过的原因）
    // 真机回读值：nearFar@216、viewRotProj@224、camHi@288、camLo@304
    expect(sens.layouts.current.offsets.nearFar).toBe(216);
    expect(sens.layouts.current.offsets.viewRotProj).toBe(224);
    expect(sens.layouts.current.offsets.camHi).toBe(288);
    expect(sens.layouts.current.offsets.camLo).toBe(304);
    expect(sens.offsetMembers).toEqual(['nearFar', 'viewRotProj', 'camHi', 'camLo']);
    expect(declaredDiff(sens.layouts.current)).toHaveLength(4);
    expect(isRuleSensitive(sens)).toBe(true);
  });

  it('守卫自检：修复前 11 份副本的裸 nearFar 写法会被判为规则敏感（nearFar @216 ≠ @224）；钉 @align(16) 后不敏感且与 CPU 一致', () => {
    const bare = [
      'struct CameraUniforms {',
      '  viewMatrix      : mat4x4<f32>,',
      '  projMatrix      : mat4x4<f32>,',
      '  viewProjMatrix  : mat4x4<f32>,',
      '  cameraPosition  : vec4<f32>,',
      '  viewportSize    : vec2<f32>,',
      '  nearFar         : vec2<f32>,',
      '}',
    ].join('\n');
    const bareDefs = collectWgslDefs(blankWgslComments(bare));
    const bareSens = ruleSensitivity(structDef(bareDefs, 'CameraUniforms'), bareDefs);
    expect(bareSens.offsetMembers).toEqual(['nearFar']);
    expect(bareSens.layouts.legacy.offsets.nearFar).toBe(224);
    expect(bareSens.layouts.current.offsets.nearFar).toBe(216);
    expect(bareSens.sizeDiffers).toBe(true); // 240（旧）≠ 224
    expect(isRuleSensitive(bareSens)).toBe(true);

    // 与 CPU 偏移对账：旧规则下一致，现行规则下 nearFar 差 16 B
    const six: Record<string, number> = Object.fromEntries(CANONICAL.slice(0, 6));
    const bareDiff = reconcileOffsets(structDef(bareDefs, 'CameraUniforms'), bareDefs, six, CAMERA_UBO_SIZE);
    expect(bareDiff).toHaveLength(1);
    expect(bareDiff[0]).toContain('nearFar: shader @216 ≠ CPU @224');

    // 2026-11-25 起 11 份副本的写法：钉住后两种规则下都不敏感、都与 CPU 一致
    const pinned = bare.replace('nearFar         : vec2<f32>', '@align(16) nearFar : vec2<f32>');
    expect(pinned).not.toBe(bare);
    const pinnedDefs = collectWgslDefs(blankWgslComments(pinned));
    const pinnedSens = ruleSensitivity(structDef(pinnedDefs, 'CameraUniforms'), pinnedDefs);
    expect(isRuleSensitive(pinnedSens)).toBe(false);
    expect(pinnedSens.layouts.current.offsets.nearFar).toBe(224);
    expect(pinnedSens.layouts.current.size).toBe(240);
    expect(reconcileOffsets(structDef(pinnedDefs, 'CameraUniforms'), pinnedDefs, six, CAMERA_UBO_SIZE)).toEqual([]);
  });

  it('CAMERA_UBO_SIZE 覆盖整个尾段（camLo @320 + 16B）', () => {
    expect(CAMERA_UBO_SIZE).toBe(CAMERA_UBO_OFFSETS.camLo + 16);
  });
});

describe('PickShader 矩阵 RTC（flag=2）分派与 GBufferShader 同构', () => {
  // flag=2（Primitive transSplit / Model 图元）在 pick 视图里若落进 flag=1 分支，
  // glTF 米制局部坐标会被当作「相对几何中心的归一化偏移」——拾取代理放大
  // 6378137 倍并挪到离相机 1-2 个地球半径处，画面里的模型拾取不到（35 页卡车
  // 像素 4 个采样点仅 1 个命中，2026-11-24 实测）。两个 shader 必须同款分支、
  // 且 2.0 先于 0.5 判别。
  it('两个 shader 都含矩阵 RTC 分支，且 flag=2 判别位于 flag=1 之前', () => {
    for (const [label, src] of [['GBufferShader', GBUFFER_SHADER], ['PickShader', PICK_SHADER]] as const) {
      const code = blankWgslComments(src);
      const i2 = code.indexOf('originHi.w > 1.5');
      const i1 = code.indexOf('originHi.w > 0.5');
      expect(i2, `${label} 缺 flag=2（> 1.5）分支`).toBeGreaterThan(-1);
      expect(i1, `${label} 缺 flag=1（> 0.5）分支`).toBeGreaterThan(-1);
      expect(i2, `${label} flag=2 分支须先于 flag=1（2.0 同时 > 0.5）`).toBeLessThan(i1);
    }
  });

  it('PickShader 的矩阵 RTC 相对相机坐标式与 GBufferShader 逐字相同', () => {
    const expr = /let pRelEye = local \+ model\.originLo\.xyz\s*\+\s*\(model\.originHi\.xyz - camera\.camHi\.xyz\)\s*-\s*camera\.camLo\.xyz;/;
    expect(GBUFFER_SHADER).toMatch(expr);
    expect(PICK_SHADER).toMatch(expr);
  });
});

describe('世界坐标图元（flag=0）的相机相对精度裁剪路径：三个图元着色器同式，不再读 camera.viewProjMatrix', () => {
  // 2026-11-27：flag=0（影像瓦片 / 地形瓦片 / 实体线面 / GeoJSON / 风场箭头……）的裁剪
  // 坐标原为 camera.viewProjMatrix × worldPos——f32 的视投影矩阵乘约 1 的绝对世界
  // 坐标，大数相乘相消后只剩 1e-4 量级，舍入误差放大成米级深度噪声（检查 agent 用
  // 真机 GPU 输入复算：3 km 机位 −3~+5 m、30 km −7~−0.4 m），贴地图元的深度偏置
  // （米级）成了「噪声对噪声」。改成 viewRotProj × (worldPos − camHi − camLo)：worldPos
  // 与 camHi 同量级，f32 相减精确（Sterbenz 引理），剩下的只有顶点自身的 f32 量化。
  // 三个着色器读的都是相机 UBO 的 RTC 尾段——Scene / PickPass / TransparentPass 的
  // 相机缓冲必须写全（TransparentPass 的尾段由 tests/scene/transparentCameraRtcTail.spec.ts
  // 与 Scene 同帧逐位对账）。

  /** 去注释后是否还在读 `camera.viewProjMatrix`（旧的粗裁剪路径）。struct 里的成员声明
   *  不带 `camera.` 前缀，不算——成员留在布局里当占位，只是没人再读。 */
  const readsViewProjMatrix = (wgsl: string): boolean =>
    /camera\.viewProjMatrix\b/.test(blankWgslComments(wgsl));

  /** flag=0 的相对相机坐标式（worldPos / worldPos4 两种变量名，各着色器按实际为准）。 */
  const REL_EXPR = /let pRelEye = worldPos4?\.xyz - camera\.camHi\.xyz - camera\.camLo\.xyz;/g;
  /** 相对相机坐标 → 裁剪坐标：去掉平移列的投影矩阵。 */
  const CLIP_EXPR = /camera\.viewRotProj\s*\*\s*vec4<f32>\(pRelEye,\s*1\.0\)/;

  /** 三个着色器里 flag=0 分支用的世界坐标变量名。 */
  const WORLD_CLIP_SHADERS = [
    { label: 'GBUFFER_SHADER', worldPos: 'worldPos4', wgsl: GBUFFER_SHADER },
    { label: 'PICK_SHADER', worldPos: 'worldPos', wgsl: PICK_SHADER },
    { label: 'TRANSPARENT_ACCUMULATION_SHADER', worldPos: 'worldPos4', wgsl: TRANSPARENT_ACCUMULATION_SHADER },
  ] as const;

  it.each(WORLD_CLIP_SHADERS)(
    '$label：flag=0 裁剪 = viewRotProj × (worldPos − camHi − camLo, 1)，世界坐标式恰一处，不再读 camera.viewProjMatrix',
    ({ worldPos, wgsl }) => {
      const code = blankWgslComments(wgsl);
      expect([...code.matchAll(REL_EXPR)].map((m) => m[0]))
        .toEqual([`let pRelEye = ${worldPos}.xyz - camera.camHi.xyz - camera.camLo.xyz;`]);
      expect(code).toMatch(CLIP_EXPR);
      expect(readsViewProjMatrix(wgsl), '旧的粗裁剪路径 camera.viewProjMatrix × worldPos 又回来了').toBe(false);
    },
  );

  it('GBufferShader：新路径落在 flag=0 的 else 分支里（flag=1 判别之后、深度偏置调用之前），flag=1 / flag=2 分支原样', () => {
    const code = blankWgslComments(GBUFFER_SHADER);
    const iFlag1 = code.indexOf('originHi.w > 0.5');
    const iRel = code.indexOf('let pRelEye = worldPos4.xyz');
    // 调用点而非定义：GROUND_DEPTH_BIAS_WGSL（含 fn groundDepthBiasClip 的定义）插在 vs_main 之前
    const iBias = code.indexOf('groundDepthBiasClip(out.clipPosition');
    expect(iFlag1).toBeGreaterThan(-1);
    expect(iBias).toBeGreaterThan(-1);
    expect(iRel).toBeGreaterThan(iFlag1);
    expect(iBias).toBeGreaterThan(iRel);
    // else 分支体（相对坐标式 → 收尾花括号）：裁剪坐标 = viewRotProj × (pRelEye, 1)
    const body = code.slice(iRel, code.indexOf('}', iRel));
    expect(body).toMatch(/out\.clipPosition\s*=\s*camera\.viewRotProj \* vec4<f32>\(pRelEye, 1\.0\);/);
    // flag=1 / flag=2 分支的同名式各一处，仍是 hi/lo 差分（没被顺手改掉）
    expect(code).toContain('let pRelEye = in.position + dHi + dLo;');
    expect(code).toMatch(/let pRelEye = local \+ model\.originLo\.xyz\s*\+\s*\(model\.originHi\.xyz - camera\.camHi\.xyz\)\s*-\s*camera\.camLo\.xyz;/);
  });

  it('PickShader：新路径是 clipPosFor 的末尾返回（flag=1 返回之后），两个顶点入口都经 clipPosFor', () => {
    const code = blankWgslComments(PICK_SHADER);
    const iFlag1 = code.indexOf('originHi.w > 0.5');
    const iRel = code.indexOf('let pRelEye = worldPos.xyz');
    expect(iRel).toBeGreaterThan(iFlag1);
    // 函数体收尾（相对坐标式 → 收尾花括号）：return viewRotProj × (pRelEye, 1)
    const body = code.slice(iRel, code.indexOf('}', iRel));
    expect(body).toMatch(/return camera\.viewRotProj \* vec4<f32>\(pRelEye, 1\.0\);/);
    // vs_main / vs_instanced 两个入口：裁剪坐标都来自 clipPosFor(in.position, worldPos)
    expect(code).toContain('fn vs_main(');
    expect(code).toContain('fn vs_instanced(');
    expect(code.match(/groundDepthBiasClip\(clipPosFor\(in\.position, worldPos\)/g)).toHaveLength(2);
  });

  it('TransparentShader：普通网格与屏幕空间 ribbon 两个分支都从同一份 clip（viewRotProj）出发，侧向量同样经 viewRotProj', () => {
    const code = blankWgslComments(TRANSPARENT_ACCUMULATION_SHADER);
    // 2026-12-06 起三条裁剪路径（flag=2 / flag=1 / flag=0）各在自己的分支里给 clip 赋值，
    // 都是 viewRotProj × (pRelEye, 1)
    expect(code.match(/clip\s*=\s*camera\.viewRotProj\s*\*\s*vec4<f32>\(pRelEye,\s*1\.0\);/g)).toHaveLength(3);
    // 方向向量 w = 0：平移列不参与，与 viewProjMatrix 等价，但只留一份投影矩阵
    expect(code).toMatch(/let\s+sideClip\s*=\s*\(camera\.viewRotProj\s*\*\s*vec4<f32>\(side,\s*0\.0\)\)\.xy;/);
    // ribbon：只在 clip.xy 上做像素展开，z / w 原样（深度不被动）
    expect(code).toMatch(/out\.clipPos\s*=\s*vec4<f32>\(clip\.xy \+ sgn \* offPx \/ halfVp \* w,\s*clip\.z,\s*clip\.w\);/);
    // 普通网格：直接用 clip
    expect(code).toMatch(/out\.clipPos\s*=\s*clip;/);
  });

  it('TransparentShader：flag=2 / flag=1 / flag=0 三条裁剪路径与 GBufferShader 同构（2026-12-06 起分派 RTC，此前带 origin 的半透明图元 0 像素）', () => {
    // 背景：Primitive._updateModelUBO 对带 origin 的图元一直写 flag=1（矩阵 RTC 写 2），
    // 但透明管线此前不分派——「相对几何中心的偏移」（幅度 ~1e-3）被当成世界坐标投影，
    // 落到地心附近 → 0 像素且零报错（115 页可视域网格 / 拟建楼，独立检查 2026-12-05 实证）。
    const code = blankWgslComments(TRANSPARENT_ACCUMULATION_SHADER);
    const i2 = code.indexOf('originHi.w > 1.5');
    const i1 = code.indexOf('originHi.w > 0.5');
    expect(i2, '缺 flag=2（> 1.5）分支').toBeGreaterThan(-1);
    expect(i1, '缺 flag=1（> 0.5）分支').toBeGreaterThan(-1);
    expect(i2, 'flag=2 分支须先于 flag=1（2.0 同时 > 0.5）').toBeLessThan(i1);
    // flag=2：顶点 = 模型局部坐标，线性部分取 modelMatrix 3×3，平移列来自 originHi/Lo
    expect(code).toMatch(/let pRelEye = local \+ model\.originLo\.xyz\s*\+\s*\(model\.originHi\.xyz - camera\.camHi\.xyz\)\s*-\s*camera\.camLo\.xyz;/);
    expect(code).toMatch(/let local = vec3<f32>\(\s*m3\[0\]\[0\] \* p3\.x \+ m3\[1\]\[0\] \* p3\.y \+ m3\[2\]\[0\] \* p3\.z,/);
    expect(code).toMatch(/worldPos\s*=\s*model\.originHi\.xyz \+ model\.originLo\.xyz \+ local;/);
    // flag=1：顶点 = 相对几何中心的偏移，hi/lo 差分（与 GBufferShader 同名式）
    expect(code).toContain('let pRelEye = in.position + dHi + dLo;');
    expect(code).toMatch(/worldPos\s*=\s*model\.originHi\.xyz \+ model\.originLo\.xyz \+ in\.position;/);
    // flag=0：世界坐标的相机相对精度路径落在最后的 else 分支里（flag=1 判别之后、深度偏置调用之前）
    const iRel = code.indexOf('let pRelEye = worldPos4.xyz');
    const iBias = code.indexOf('groundDepthBiasClip(out.clipPos');
    expect(iRel).toBeGreaterThan(i1);
    expect(iBias).toBeGreaterThan(iRel);
    const body = code.slice(iRel, code.indexOf('}', iRel));
    expect(body).toMatch(/clip\s*=\s*camera\.viewRotProj \* vec4<f32>\(pRelEye, 1\.0\);/);
    // 三条路径之后世界坐标 / 法线 / uv 才写出，且 ribbon 分支读的仍是这份 clip
    expect(iBias).toBeGreaterThan(code.indexOf('out.worldPos    = worldPos;'));
  });

  it('TransparentShader 守卫自检：删掉 flag=1 分支 / 调换 flag=2 与 flag=1 判别顺序 / 三个分支少一个赋值，都会被抓', () => {
    const current = blankWgslComments(TRANSPARENT_ACCUMULATION_SHADER);
    const check = (wgsl: string): string[] => {
      const problems: string[] = [];
      const c = blankWgslComments(wgsl);
      const i2 = c.indexOf('originHi.w > 1.5');
      const i1 = c.indexOf('originHi.w > 0.5');
      if (i2 < 0) problems.push('flag=2 分支缺失');
      if (i1 < 0) problems.push('flag=1 分支缺失');
      if (i2 >= 0 && i1 >= 0 && i2 > i1) problems.push('flag=2 须先于 flag=1');
      if (!c.includes('let pRelEye = in.position + dHi + dLo;')) problems.push('flag=1 相对相机坐标式缺失');
      if ((c.match(/clip\s*=\s*camera\.viewRotProj\s*\*\s*vec4<f32>\(pRelEye,\s*1\.0\);/g) ?? []).length !== 3) problems.push('clip 赋值数 ≠ 3');
      return problems;
    };
    expect(check(current)).toEqual([]);
    // ① 退回「不分派」的旧写法：只剩世界坐标式
    const start = current.indexOf('if (model.originHi.w > 1.5) {');
    const end = current.indexOf('let pRelEye = worldPos4.xyz');
    const noDispatch = current.slice(0, start) + current.slice(end);
    expect(check(noDispatch)).toContain('flag=2 分支缺失');
    expect(check(noDispatch)).toContain('flag=1 相对相机坐标式缺失');
    // ② 判别阈值对调（flag=2 的位置写成 > 0.5、flag=1 的位置写成 > 1.5 → 值 2.0 落进第一分支即
    //    「矩阵 RTC」体，值 1.0 落进第二分支即「origin RTC」体——两个体的公式对不上各自的顶点约定）
    const swapped = current
      .replace('originHi.w > 1.5', '@@FLAG2@@')
      .replace('originHi.w > 0.5', 'originHi.w > 1.5')
      .replace('@@FLAG2@@', 'originHi.w > 0.5');
    expect(swapped).not.toBe(current);
    expect(check(swapped)).toContain('flag=2 须先于 flag=1');
    // 结构写法：`if (> 1.5) {矩阵 RTC} else if (> 0.5) {origin RTC} else {世界坐标}`
    expect(current).toMatch(/if \(model\.originHi\.w > 1\.5\) \{[\s\S]*\} else if \(model\.originHi\.w > 0\.5\) \{[\s\S]*\} else \{/);
    expect(swapped).not.toMatch(/if \(model\.originHi\.w > 1\.5\) \{[\s\S]*\} else if \(model\.originHi\.w > 0\.5\) \{[\s\S]*\} else \{/);
    // ③ 三个分支少一个 clip 赋值（WGSL 里 clip 变成未初始化就用——真机编译期错误，node 抓不到，这里钉文本）
    const firstAssign = /clip\s*=\s*camera\.viewRotProj \* vec4<f32>\(pRelEye, 1\.0\);/;
    expect(current.match(firstAssign)).not.toBeNull();
    const missingOne = current.replace(firstAssign, 'clip = vec4<f32>(0.0);');
    expect(check(missingOne)).toContain('clip 赋值数 ≠ 3');
  });

  it('守卫自检：把 flag=0 分支换回旧写法（camera.viewProjMatrix × worldPos）会被抓', () => {
    const current = blankWgslComments(GBUFFER_SHADER);
    expect(readsViewProjMatrix(current)).toBe(false);
    // 只换 flag=0 那一处：它的赋值是三条路径里唯一后面直接跟收尾花括号、且花括号后
    // 不接 else 的（flag=2 / flag=1 的后面分别是 `} else if` / `} else {`）。
    const flag0Assign = /out\.clipPosition\s*=\s*camera\.viewRotProj \* vec4<f32>\(pRelEye, 1\.0\);(\s*\n\s*\})(?!\s*else)/g;
    expect([...current.matchAll(flag0Assign)]).toHaveLength(1);
    const reverted = current.replace(flag0Assign, (_m, tail: string) => `out.clipPosition = camera.viewProjMatrix * worldPos4;${tail}`);
    expect(reverted).not.toBe(current);
    expect(readsViewProjMatrix(reverted)).toBe(true);
  });
});
