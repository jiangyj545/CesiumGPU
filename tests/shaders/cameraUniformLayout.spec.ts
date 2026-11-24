import { describe, expect, it } from 'vitest';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { CAMERA_UBO_OFFSETS, CAMERA_UBO_SIZE } from '../../src/renderer/CameraUniforms';
import { GBUFFER_SHADER } from '../../src/shaders/GBufferShader';
import { PICK_SHADER } from '../../src/shaders/PickShader';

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
 * 本 spec 用一个最小 WGSL uniform 布局计算器，在「vec2 对齐 16（旧规则）」与
 * 「vec2 对齐 8（Chrome 157.0.8103.80 实测规则）」两种规则下分别求 `struct CameraUniforms`
 * 各成员偏移：凡读取 RTC 尾段的 shader，两种规则下的偏移都必须等于
 * CAMERA_UBO_OFFSETS（钉法：nearFar 显式 `@align(16)`）。
 */

const SHADER_ROOT = join(__dirname, '../../src/shaders');

/** WGSL 标量/向量/矩阵在 uniform 存储里的自然 align / size（字节）。 */
const TYPE_NATURAL: Record<string, { align: number; size: number }> = {
  'f32': { align: 4, size: 4 }, 'u32': { align: 4, size: 4 }, 'i32': { align: 4, size: 4 },
  'vec2<f32>': { align: 8, size: 8 }, 'vec3<f32>': { align: 4, size: 12 }, 'vec4<f32>': { align: 16, size: 16 },
  'mat4x4<f32>': { align: 16, size: 64 },
};

interface Member { name: string; type: string; alignAttr?: number }

/** 剥 WGSL 注释（行注释 + 块注释；同 wgslLetReassign.spec 的近似）。 */
function stripWgslComments(wgsl: string): string {
  return wgsl.split('\n').map((l) => l.replace(/\/\/.*$/, '')).join('\n').replace(/\/\*[\s\S]*?\*\//g, '');
}

/** 提取 `struct <name> { ... }` 的成员表；不含该 struct 或含不支持的写法返回 null。 */
function parseStruct(wgsl: string, name: string): Member[] | null {
  const m = stripWgslComments(wgsl).match(new RegExp(`\\bstruct\\s+${name}\\s*\\{([\\s\\S]*?)\\}`));
  if (!m) return null;
  const members: Member[] = [];
  for (const raw of m[1].split('\n')) {
    const line = raw.trim();
    if (!line) continue;
    const mm = line.match(/^(?:@align\((\d+)\)\s+)?([A-Za-z_]\w*)\s*:\s*([^,]+?)\s*,?$/);
    if (!mm || TYPE_NATURAL[mm[3]] === undefined || /@/.test(mm[3])) return null;
    members.push({ name: mm[2], type: mm[3], alignAttr: mm[1] ? Number(mm[1]) : undefined });
  }
  return members;
}

/**
 * uniform 地址空间成员偏移（WGSL §14.4 布局规则）：offset = roundUp(align, cursor)。
 * `vecAlign16 = true` 为旧规则（vec2/vec3 required align 提到 16），false 为
 * Chrome 157.0.8103.80 实测的自然对齐规则；成员自带 `@align(N)` 时取两者较大值。
 */
function layoutUniform(members: Member[], vecAlign16: boolean): Record<string, number> {
  const offsets: Record<string, number> = {};
  let cursor = 0;
  for (const m of members) {
    const natural = TYPE_NATURAL[m.type];
    let align = natural.align;
    if (vecAlign16 && /^vec[23]<f32>$/.test(m.type)) align = 16;
    if (m.alignAttr !== undefined) align = Math.max(align, m.alignAttr);
    cursor = Math.ceil(cursor / align) * align;
    offsets[m.name] = cursor;
    cursor += natural.size;
  }
  return offsets;
}

/** 递归收集 .ts 文件。 */
function collectTs(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) collectTs(p, out);
    else if (name.endsWith('.ts')) out.push(p);
  }
  return out;
}

/** 提取源文件中全部 "wgsl" 标记反引号段（同 wgslLetReassign.spec）。 */
function extractWgslSegments(source: string): string[] {
  const segs: string[] = [];
  const re = /\/\*\s*wgsl\s*\*\/\s*`([\s\S]*?)`/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(source)) !== null) segs.push(m[1]);
  return segs;
}

/** 期望偏移：struct 成员名 → CPU 单一来源。 */
const EXPECTED: Record<string, number> = {
  viewMatrix: CAMERA_UBO_OFFSETS.view,
  projMatrix: CAMERA_UBO_OFFSETS.proj,
  viewProjMatrix: CAMERA_UBO_OFFSETS.viewProj,
  cameraPosition: CAMERA_UBO_OFFSETS.position,
  viewportSize: CAMERA_UBO_OFFSETS.viewportSize,
  nearFar: CAMERA_UBO_OFFSETS.nearFar,
  viewRotProj: CAMERA_UBO_OFFSETS.viewRotProj,
  camHi: CAMERA_UBO_OFFSETS.camHi,
  camLo: CAMERA_UBO_OFFSETS.camLo,
};

/** shader 代码是否读取 RTC 尾段成员（viewRotProj/camHi/camLo）——只有读它们的 shader 才受 vec2 对齐规则影响。 */
function readsRtcTail(wgsl: string): boolean {
  return /\.viewRotProj\b|\.camHi\b|\.camLo\b/.test(stripWgslComments(wgsl));
}

function layoutDiff(actual: Record<string, number>, expected: Record<string, number>): string[] {
  return Object.keys(expected)
    .filter((k) => actual[k] !== expected[k])
    .map((k) => `${k}: shader @${actual[k]} ≠ CPU @${expected[k]}`);
}

describe('相机 UBO WGSL struct 布局：两种 vec2 对齐规则下都必须与 CPU 偏移一致', () => {
  it('GBufferShader（RTC flag=1/2 消费方）两种规则下全部成员偏移 = CAMERA_UBO_OFFSETS', () => {
    const members = parseStruct(GBUFFER_SHADER, 'CameraUniforms');
    expect(members).not.toBeNull();
    for (const vecAlign16 of [true, false]) {
      const rule = vecAlign16 ? 'vec2 对齐 16（旧版 Chrome）' : 'vec2 对齐 8（Chrome 157.0.8103.80）';
      const offsets = layoutUniform(members!, vecAlign16);
      expect(layoutDiff(offsets, EXPECTED), `${rule} 规则下 GBufferShader 偏移错位`).toEqual([]);
    }
  });

  it('PickShader（拾取 RTC 消费方）两种规则下全部成员偏移 = CAMERA_UBO_OFFSETS', () => {
    const members = parseStruct(PICK_SHADER, 'CameraUniforms');
    expect(members).not.toBeNull();
    for (const vecAlign16 of [true, false]) {
      const offsets = layoutUniform(members!, vecAlign16);
      expect(layoutDiff(offsets, EXPECTED), `vecAlign16=${vecAlign16} 规则下 PickShader 偏移错位`).toEqual([]);
    }
  });

  it('src/shaders 全量：凡读取 RTC 尾段的 WGSL 段，CameraUniforms 布局在两种规则下都与 CPU 一致', () => {
    const files = collectTs(SHADER_ROOT);
    expect(files.length).toBeGreaterThan(20); // 采样健全性：shader 文件齐全
    const violations: string[] = [];
    let tailReaders = 0;
    for (const f of files) {
      extractWgslSegments(readFileSync(f, 'utf8')).forEach((seg, i) => {
        const members = parseStruct(seg, 'CameraUniforms');
        if (!members) return;
        // 不读尾段的 shader 只用到 @208 viewportSize（紧随 vec4，两种规则天然同偏移）
        const expected = readsRtcTail(seg) ? EXPECTED : { viewportSize: EXPECTED.viewportSize };
        if (readsRtcTail(seg)) tailReaders++;
        for (const vecAlign16 of [true, false]) {
          const diff = layoutDiff(layoutUniform(members, vecAlign16), expected);
          if (diff.length) {
            violations.push(`${f.split('src')[1]} [wgsl#${i}] vecAlign16=${vecAlign16}: ${diff.join('; ')}`);
          }
        }
      });
    }
    expect(tailReaders, '至少 GBuffer/Pick 两个 shader 读取 RTC 尾段').toBeGreaterThanOrEqual(2);
    expect(violations, `相机 UBO 布局随浏览器对齐规则漂移（nearFar 钉 @align(16)）：\n${violations.join('\n')}`).toEqual([]);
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
    const legacy = layoutUniform(parseStruct(buggy, 'CameraUniforms')!, true);
    expect(layoutDiff(legacy, EXPECTED)).toEqual([]); // 旧规则下碰巧正确（= 当年实机能过的原因）
    const chrome157 = layoutUniform(parseStruct(buggy, 'CameraUniforms')!, false);
    // 真机回读值：nearFar@216、viewRotProj@224、camHi@288、camLo@304
    expect(chrome157.nearFar).toBe(216);
    expect(chrome157.viewRotProj).toBe(224);
    expect(chrome157.camHi).toBe(288);
    expect(chrome157.camLo).toBe(304);
    expect(layoutDiff(chrome157, EXPECTED)).toHaveLength(4);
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
      const code = stripWgslComments(src);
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
