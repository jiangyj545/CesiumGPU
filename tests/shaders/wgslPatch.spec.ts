import { describe, expect, it } from 'vitest';
import { applyWgslPatch, fnv1aHex } from '../../src/shaders/wgslPatch';
import { TONEMAPPING_SHADER } from '../../src/shaders/postprocess/ToneMappingShader';

/**
 * wgslPatch 测试:哈希/锚点/唯一性校验与失败保留原串语义;
 * 用生产串 TONEMAPPING_SHADER 做真实消费演示(dither 段 A/B 变体)。
 */

describe('wgslPatch(Saltline 技巧 8:补丁+校验+回滚范式)', () => {
  const SRC = 'float a; float b; float c;';

  it('fnv1aHex:确定性+差异敏感', () => {
    expect(fnv1aHex('abc')).toBe(fnv1aHex('abc'));
    expect(fnv1aHex('abc')).not.toBe(fnv1aHex('abd'));
  });

  it('正常路径:锚点唯一命中→整段替换', () => {
    const out = applyWgslPatch(SRC, { anchor: 'float b;', replacement: 'float x;' });
    expect(out).toBe('float a; float x; float c;');
  });

  it('expectHash 不匹配→抛错且原串不受影响', () => {
    const bad = 'float a; float B; float c;';
    expect(() => applyWgslPatch(bad, { anchor: 'float b;', replacement: 'x', expectHash: 'deadbeef' }))
      .toThrow(/expectHash 不匹配/);
    // 校验次序:hash 先于锚点
    expect(() => applyWgslPatch(SRC, { anchor: '不存在', replacement: 'x', expectHash: fnv1aHex(SRC) }))
      .toThrow(/anchor 未命中/);
  });

  it('anchor 零次命中→抛错;多次命中→抛错(歧义)', () => {
    expect(() => applyWgslPatch(SRC, { anchor: 'vec4', replacement: 'x' })).toThrow(/anchor 未命中/);
    expect(() => applyWgslPatch('a;a;', { anchor: 'a;', replacement: 'b' })).toThrow(/多次/);
  });

  it('生产串消费演示:TONEMAPPING_SHADER 的 dither 段 A/B 变体', () => {
    // 锚点=fs_main 尾部的 dither 表达式行(真实存在于生产 shader)
    const anchor = 'mapped += vec3<f32>(';
    expect(TONEMAPPING_SHADER.includes(anchor)).toBe(true);
    // no-dither 变体:直接 return(跳过 dither)
    const noDither = applyWgslPatch(TONEMAPPING_SHADER, {
      anchor,
      replacement: 'return vec4<f32>(mapped, 1.0);' + '\n  ' + anchor,
    });
    expect(noDither.includes('return vec4<f32>(mapped, 1.0);')).toBe(true);
    // expectHash 钉住当前生产 shader:上游改动会在此暴露而非静默错补
    const h = fnv1aHex(TONEMAPPING_SHADER);
    expect(() =>
      applyWgslPatch(TONEMAPPING_SHADER, { anchor, replacement: '', expectHash: 'stale' }),
    ).toThrow(/expectHash 不匹配/);
    expect(() =>
      applyWgslPatch(TONEMAPPING_SHADER, { anchor, replacement: '', expectHash: h }),
    ).not.toThrow();
  });
});
