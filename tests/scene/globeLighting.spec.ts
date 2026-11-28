import { describe, expect, it } from 'vitest';
import { GBufferPass } from '../../src/scene/passes/GBufferPass';
import {
  GBUFFER_SHADER,
  GLOBE_MARKER_THRESHOLD,
  GLOBE_SURFACE_MARKER,
} from '../../src/shaders/GBufferShader';
import {
  GLOBE_AMBIENT_FLOOR,
  LIGHTING_SHADER,
  LIGHTING_SHADER_SHADOW,
  globeShade,
} from '../../src/shaders/LightingShader';

/**
 * Globe.enableLighting 语义（CesiumJS 对齐）：默认 true（与 CesiumJS
 * `globe.enableLighting = true` 一致），
 * 球面（底座 + 影像瓦片 + 地形瓦片 + 极地塗充）走 globe 专用管线（fs_globe 在法线 w 通道打地表标记）。
 * 光照 pass 据标记处理地表像素，
 * 与模型同口径走光照循环 / CSSM 阴影 / 云影 / AP 雾 / limb haze，只有三处地表
 * 特例：镜面项置零（gGlobeSpecScale = 0）+ 循环后总系数下限 ≥ 反照率×0.3 +
 * LDR 尾段跳过 Reinhard/gamma（影像/地形纹理是 sRGB 显示色数据，二次提亮会
 * 让画面 2 倍变亮）。false 时球面走 unlit 管线输出原始 albedo（旧行为保留）。
 *
 * 曝光校准与夜面下限见 LightingShader 的 globeShade 纯函数与其 WGSL 实现；
 * 原默认 false 的理由（背光半球 ambient×albedo ≈ 5% 黑成洞）已由夜面下限解决。
 *
 * node 环境无 WebGPU：mock pass encoder 记录 setPipeline 调用序列，
 * 验证纯逻辑（何时切管线、画完恢复），不验证 GPU 行为。
 */

/** 最小 GPURenderPipeline 替身（用标签区分实例）。 */
function fakePipeline(label: string): GPURenderPipeline {
  return { label } as unknown as GPURenderPipeline;
}

/** 记录 setPipeline / draw 调用序列的 pass encoder 替身。 */
function fakePass() {
  const calls: Array<{ fn: string; arg?: string }> = [];
  return {
    calls,
    pass: {
      setPipeline(p: { label?: string }) {
        calls.push({ fn: 'setPipeline', arg: p.label });
      },
      setBindGroup() { /* unused */ },
      setVertexBuffer() { /* unused */ },
      setIndexBuffer() { /* unused */ },
      drawIndexed() {
        calls.push({ fn: 'draw' });
      },
      draw() {
        calls.push({ fn: 'draw' });
      },
      end() { /* unused */ },
    } as unknown as GPURenderPassEncoder,
  };
}

/** Globe 替身：只暴露 GBufferPass.execute 访问的表面。 */
function fakeGlobe(show: boolean, enableLighting: boolean, withPrimitive = true) {
  return {
    show,
    enableLighting,
    primitive: withPrimitive
      ? ({
          label: 'base',
          drawOpaque(pass: GPURenderPassEncoder) {
            pass.drawIndexed(6);
          },
        } as never)
      : null,
    drawTiles(pass: GPURenderPassEncoder) {
      pass.drawIndexed(3); // 记一次 draw 即可
    },
  } as never;
}

/** GBufferPass.execute 只用到 inputs 的这些字段；primitives.opaque 为空。 */
function makeInputs(
  globe: never,
  unlitPipeline: GPURenderPipeline | null,
  globePipeline: GPURenderPipeline = fakePipeline('globe'),
) {
  return {
    globe,
    primitives: { opaque: [] },
    cameraBindGroup: {} as GPUBindGroup,
    opaquePipeline: fakePipeline('opaque'),
    unlitPipeline,
    globePipeline,
    frustumCullingEnabled: () => false,
  };
}

function makePass(inputs: ReturnType<typeof makeInputs>) {
  const ctx = { device: {} } as never;
  const pass = new GBufferPass(ctx, 4, 4, inputs as never);
  const { calls, pass: encoder } = fakePass();
  // 测试替身：拦截私有渲染通道创建（node 下没有真实 GPU 纹理）
  (pass as unknown as Record<string, unknown>)['_beginRenderPass'] = () => encoder;
  return { pass, calls };
}

describe('Globe.enableLighting 管线切换', () => {
  it('enableLighting 默认 true（与 CesiumJS 默认一致）', async () => {
    const { Globe } = await import('../../src/scene/Globe');
    // 字段初始化不触 GPU，context 最小替身即可
    const globe = new Globe({ device: {} } as never);
    expect(globe.enableLighting).toBe(true);
  });

  it('enableLighting 设为 false 保持 false（公共字段，可关回无光照底图）', async () => {
    const { Globe } = await import('../../src/scene/Globe');
    const globe = new Globe({ device: {} } as never);
    globe.enableLighting = false;
    expect(globe.enableLighting).toBe(false);
  });

  it('enableLighting=false 时球面走 unlit 管线，画完恢复 opaque', () => {
    const globe = fakeGlobe(true, false);
    const { pass, calls } = makePass(makeInputs(globe, fakePipeline('unlit')));
    pass.execute({} as GPUCommandEncoder);
    const pipelines = calls.filter((c) => c.fn === 'setPipeline').map((c) => c.arg);
    // 序列：初始 opaque → 球体 unlit → 恢复 opaque
    expect(pipelines).toEqual(['opaque', 'unlit', 'opaque']);
  });

  it('enableLighting=true 时球面走 globe 专用管线（fs_globe 地表标记），画完恢复 opaque', () => {
    const globe = fakeGlobe(true, true);
    const { pass, calls } = makePass(makeInputs(globe, fakePipeline('unlit')));
    pass.execute({} as GPUCommandEncoder);
    const pipelines = calls.filter((c) => c.fn === 'setPipeline').map((c) => c.arg);
    // 序列：初始 opaque → 球体 globe 专用管线 → 恢复 opaque
    expect(pipelines).toEqual(['opaque', 'globe', 'opaque']);
  });

  it('unlitPipeline=null 且 enableLighting=false 时安全回退 opaque（不崩溃）', () => {
    const globe = fakeGlobe(true, false);
    const { pass, calls } = makePass(makeInputs(globe, null));
    expect(() => pass.execute({} as GPUCommandEncoder)).not.toThrow();
    const pipelines = calls.filter((c) => c.fn === 'setPipeline').map((c) => c.arg);
    expect(pipelines.every((p) => p === 'opaque')).toBe(true);
  });

  it('globe.show=false 时不绘制球体', () => {
    const globe = fakeGlobe(false, false);
    const { pass, calls } = makePass(makeInputs(globe, fakePipeline('unlit')));
    pass.execute({} as GPUCommandEncoder);
    expect(calls.some((c) => c.fn === 'draw')).toBe(false);
    // 只有 execute 开头的初始 setPipeline
    expect(calls.filter((c) => c.fn === 'setPipeline')).toHaveLength(1);
  });
});

describe('globeShade 纯函数（LightingShader 地表分支的标量对应，默认灯参数）', () => {
  it('平地正对默认灯（N·L≈0.8）→ 系数 ≈1.0（±10% 曝光校准）', () => {
    // 默认灯 intensity 1.2、ambient 0.08：0.8×1.2+0.08 = 1.04
    const s = globeShade(0.8, 1.2, 0.08);
    expect(s).toBeCloseTo(1.04, 5);
    expect(s).toBeGreaterThanOrEqual(0.9);
    expect(s).toBeLessThanOrEqual(1.1);
  });

  it('背光（N·L=−1）与掠射（N·L=0）→ 等于下限（夜面 ≥ 反照率×0.3）', () => {
    expect(globeShade(-1, 1.2, 0.08)).toBe(GLOBE_AMBIENT_FLOOR);
    expect(globeShade(0, 1.2, 0.08)).toBe(GLOBE_AMBIENT_FLOOR);
  });

  it('随 N·L 单调非递减（膝点 N·L = (floor−ambient)/intensity ≈ 0.1833）', () => {
    const shade = (n: number) => globeShade(n, 1.2, 0.08);
    const seq = [0.1, 0.2, 0.5, 0.8, 1.0].map(shade);
    for (let i = 0; i < seq.length - 1; i++) {
      expect(seq[i + 1]).toBeGreaterThanOrEqual(seq[i]);
    }
    // 膝点之后严格递增：0.5→0.68、0.8→1.04
    expect(shade(0.5)).toBeCloseTo(0.68, 5);
    expect(shade(0.8)).toBeCloseTo(1.04, 5);
  });
});

describe('G-Buffer 地表标记契约（GBufferShader ↔ LightingShader）', () => {
  it('GBUFFER_SHADER：fs_globe 入口存在且法线 w 通道写地表标记', () => {
    expect(GBUFFER_SHADER).toContain('fn fs_globe');
    expect(GBUFFER_SHADER).toContain(`normalize(in.worldNormal), ${GLOBE_SURFACE_MARKER}`);
  });

  it('fs_main / fs_unlit 的法线 w 约定不变（1.0 = lit、0.0 = unlit）', () => {
    expect(GBUFFER_SHADER).toContain('normalize(in.worldNormal), 1.0)');      // fs_main
    expect(GBUFFER_SHADER).toContain('vec4<f32>(vec3<f32>(0.0), 0.0)');       // fs_unlit
  });

  it('LIGHTING_SHADER 地表特例契约', () => {
    const src = LIGHTING_SHADER; // LDR 变体继承 SHADER_CORE 的地表特例
    // 地表标记判定 + 镜面置零
    expect(src).toContain(`normal4.w > 0.25 && normal4.w < ${GLOBE_MARKER_THRESHOLD}`);
    expect(src).toContain('var<private> gGlobeSpecScale : f32 = 1.0;');
    expect(src).toContain('gGlobeSpecScale = 0.0;');
    expect(src).toContain('let specular = pow(NdotH, 32.0) * 0.3 * gGlobeSpecScale;');
    // 循环后总系数下限（夜面 / 阴影内兜底）
    expect(src).toContain(`color = max(color, albedo * vec3<f32>(${GLOBE_AMBIENT_FLOOR}))`);
    // LDR 尾段守卫数 = 2（Reinhard + gamma 各一处）
    expect(src.match(/if \(!isGlobe\) \{/g)?.length).toBe(2);
    expect(src).toContain('if (!isGlobe) {\n    color = color / (color + vec3<f32>(1.0));\n  }');
    expect(src).toContain('if (!isGlobe) {\n    color = pow(color, vec3<f32>(1.0 / 2.2));\n  }');
    // 无地表特例旁路；ambient 行未取 max（防 1.26 超差）
    expect(src).not.toContain('return vec4<f32>(albedo * shade, 1.0)');
  });

  it('带 CSSM 阴影注入的变体同样继承地表分支（锚点拼接不受影响）', () => {
    // injectShadowCore 在模块加载时若锚点漂移会抛错——本文件顶部 import 已是金丝雀
    expect(LIGHTING_SHADER_SHADOW).toContain('normal4.w < 0.75');
    expect(LIGHTING_SHADER_SHADOW).toContain('gGlobeSpecScale = 0.0;');
    expect(LIGHTING_SHADER_SHADOW).toContain('color = max(color, albedo * vec3<f32>(0.3))');
    expect(LIGHTING_SHADER_SHADOW).toContain('if (!isGlobe) {');
  });
});
