import { describe, expect, it } from 'vitest';
import {
  FOAM_FILAMENTS_PARAMS,
  resolveTextureUrl,
} from '../../src/effect/FoamFilamentsTexture';
import {
  OCEAN_FFT_RENDER_SHADER,
  OCEAN_RENDER_PARAMS_UBO_BYTES,
} from '../../src/shaders/OceanFFTShader';

/**
 * L96 细丝泡沫贴图验证（无 GPU adapter，纯静态/纯函数）：
 *   1. FOAM_FILAMENTS_PARAMS 参数表 = 参考实现 foam.ts foamCoverage 数值
 *      （双尺度采样 / 旋转矩阵 / 调制下限 / 漂移速度——防 WGSL 内联值漂移）
 *   2. resolveTextureUrl 相对路径拼接纯函数（示例页 ../ 上跳等）
 *   3. OCEAN_FFT_RENDER_SHADER 源串结构断言（binding 24 声明 / lookParamsC.w
 *      短路分支 / 乘法调制语义 / textureSample 自动 mip——非 textureSampleLevel）
 * 网络加载路径（FoamFilamentsTexture.load 的 fetch → createImageBitmap →
 * copyExternalImageToTexture）依赖真实 GPU + 网络，不在此测（headless 无 adapter）。
 */

describe('FOAM_FILAMENTS_PARAMS 参数表（单一来源，WGSL 内联同值）', () => {
  it('主尺度对齐参考 foam.ts：foamUV * vec2(0.055, 0.038)', () => {
    expect(FOAM_FILAMENTS_PARAMS.filamentsScale).toEqual([0.055, 0.038]);
  });

  it('detail 旋转矩阵对齐参考：mat2(0.8,-0.6,0.6,0.8)（列主序）', () => {
    expect(FOAM_FILAMENTS_PARAMS.detailRotate).toEqual([0.8, -0.6, 0.6, 0.8]);
  });

  it('detail 尺度与偏移对齐参考：vec2(0.17,0.13) + 0.37', () => {
    expect(FOAM_FILAMENTS_PARAMS.detailScale).toEqual([0.17, 0.13]);
    expect(FOAM_FILAMENTS_PARAMS.detailOffset).toBe(0.37);
  });

  it('调制下限对齐参考：pattern = filaments * mix(0.85, 1, detail)', () => {
    expect(FOAM_FILAMENTS_PARAMS.detailMixLo).toBe(0.85);
  });

  it('漂移速度 = 参考默认风速 12 m/s × 0.035 ≈ 0.42 m/s', () => {
    expect(FOAM_FILAMENTS_PARAMS.driftSpeed).toBeCloseTo(12 * 0.035, 6);
  });

  it('默认贴图地址指向 public/images/foam-filaments.png', () => {
    expect(FOAM_FILAMENTS_PARAMS.defaultUrl).toBe('images/foam-filaments.png');
  });
});

describe('resolveTextureUrl 相对路径拼接（纯函数）', () => {
  it('示例页目录 ../ 上跳回站点根：/examples/ → images/…', () => {
    expect(resolveTextureUrl('../', 'images/foam-filaments.png'))
      .toBe('images/foam-filaments.png');
  });

  it('baseDir 无尾斜杠自动补齐', () => {
    expect(resolveTextureUrl('..', 'images/foam-filaments.png'))
      .toBe('images/foam-filaments.png');
  });

  it('./ 当前目录段被消解', () => {
    expect(resolveTextureUrl('./examples/', './images/foam-filaments.png'))
      .toBe('examples/images/foam-filaments.png');
  });

  it('多级 .. 逐级上跳，上跳超出根时停在根（防越界）', () => {
    expect(resolveTextureUrl('a/b/c/', '../../images/x.png')).toBe('a/images/x.png');
    expect(resolveTextureUrl('../../', '../../images/x.png')).toBe('images/x.png');
  });

  it('连续斜杠折叠为单斜杠', () => {
    expect(resolveTextureUrl('examples//', 'images//foam.png')).toBe('examples/images/foam.png');
  });
});

describe('OCEAN_FFT_RENDER_SHADER 细丝泡沫 WGSL 结构', () => {
  it('binding 26 细丝贴图声明存在（foamFilTex，texture_2d<f32>；24/25 为 R8 船体倒影）', () => {
    expect(OCEAN_FFT_RENDER_SHADER).toContain(
      '@group(0) @binding(26) var foamFilTex : texture_2d<f32>',
    );
  });

  it('lookParamsC.w=0 短路分支保护（未绑定 → 旧程序化泡沫零回归）', () => {
    expect(OCEAN_FFT_RENDER_SHADER).toContain('renderParams.lookParamsC.w > 0.5');
  });

  it('调制为乘法语义（foamMask *= pattern；不加底、不填孔隙）', () => {
    expect(OCEAN_FFT_RENDER_SHADER).toMatch(
      /foamMask \*= filaments \* mix\( 0\.85, 1\.0, detail \)/,
    );
    // 调制段内不得出现「+ detail」类加法底（加法会在透明孔隙引入灰底）
    expect(OCEAN_FFT_RENDER_SHADER).not.toMatch(/filaments \+ /);
  });

  it('双尺度采样数值内联与参数表一致（主 0.055/0.038、detail 旋转+0.17/0.13+0.37）', () => {
    expect(OCEAN_FFT_RENDER_SHADER).toContain('foamUV * vec2<f32>( 0.055, 0.038 )');
    expect(OCEAN_FFT_RENDER_SHADER).toContain(
      'mat2x2<f32>( 0.8, -0.6, 0.6, 0.8 ) * foamUV * vec2<f32>( 0.17, 0.13 ) + vec2<f32>( 0.37 )',
    );
  });

  it('采样用 textureSample 隐式导数（自动 mip：远处孔隙平均成薄纱）', () => {
    expect(OCEAN_FFT_RENDER_SHADER).toContain('textureSample( foamFilTex, smp,');
  });

  it('漂移方向：逆风波向退（windDir2 取 ocean.sysA[0].y 谱峰角；速度 0.42 m/s）', () => {
    expect(OCEAN_FFT_RENDER_SHADER).toContain('ocean.sysA[ 0 ].y');
    expect(OCEAN_FFT_RENDER_SHADER).toContain('- windDir2 * ( ocean.time * 0.42 )');
  });

  it('渲染 UBO 总长 304B（R8 倒影扩容段 @224 起；lookParamsC.w 为既有保留位启用，前 224B 布局不变）', () => {
    expect(OCEAN_RENDER_PARAMS_UBO_BYTES).toBe(304);
  });
});
