import { describe, expect, it } from 'vitest';
import { join } from 'node:path';
import { CAMERA_UBO_OFFSETS, CAMERA_UBO_SIZE } from '../../src/renderer/CameraUniforms';
import { GBUFFER_SHADER } from '../../src/shaders/GBufferShader';
import { PICK_SHADER } from '../../src/shaders/PickShader';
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

    // 至少 G-Buffer / Pick 两个 shader 读取 RTC 尾段，且都声明全部 9 个成员
    const tailReaders = copies.filter((b) => readsRtcTail(b.readMembers));
    const tailReaderFiles = tailReaders.map((b) => b.file);
    expect(tailReaderFiles).toContain('shaders/GBufferShader.ts');
    expect(tailReaderFiles).toContain('shaders/PickShader.ts');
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
