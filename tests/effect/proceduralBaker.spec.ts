import { beforeAll, describe, expect, it, vi } from 'vitest';
import { ProceduralBaker, BAKE_FSOUT_SNIPPET } from '../../src/effect/ProceduralBaker';

/**
 * ProceduralBaker(Saltline 技巧 6:MRT 双 target 一次性烘焙)mock-device
 * 记录型测试:双纹理创建/管线 fragment targets=2/单 pass draw(3)/幂等/destroy。
 * GPU 像素真值走隔离 Chrome 回读冒烟(见计划文件)。
 */

/** 记录型 mock:纹理/管线/pass/draw 调用账本。 */
function makeHarness() {
  const calls = {
    textures: [] as { label: string; size: number[]; usage: number }[],
    pipelines: [] as { label: string; targetCount: number }[],
    draws: 0,
    passes: 0,
    submits: 0,
    shaders: 0,
    destroyed: [] as string[],
  };
  const device = {
    createTexture: (o: { label: string; size: number[]; usage: number }) => {
      calls.textures.push({ label: o.label, size: o.size, usage: o.usage });
      return {
        createView: () => ({ label: o.label + '.view' }),
        destroy: () => calls.destroyed.push(o.label),
      };
    },
    createShaderModule: () => {
      calls.shaders += 1;
      return { label: 'module' };
    },
    createRenderPipeline: (o: { label: string; fragment: { targets: unknown[] } }) => {
      calls.pipelines.push({ label: o.label, targetCount: o.fragment.targets.length });
      return { label: o.label };
    },
    createCommandEncoder: () => ({
      beginRenderPass: () => {
        calls.passes += 1;
        return {
          setPipeline: () => {},
          draw: (n: number) => {
            calls.draws += n;
          },
          end: () => {},
        };
      },
      finish: () => ({ label: 'encoder' }),
    }),
  } as unknown as GPUDevice;

  const context = {
    initialized: true,
    device,
    createShaderModule: (code: string, label: string) => {
      void code;
      void label;
      calls.shaders += 1;
      return { label };
    },
    submit: () => {
      calls.submits += 1;
    },
  } as unknown as Context;

  return { context, calls };
}

import type { Context } from '../../src/renderer/Context';

// node 环境无 WebGPU 全局:注入 GPUTextureUsage 常量(与 oceanTropicalLook 同款)
beforeAll(() => {
  (globalThis as Record<string, unknown>).GPUTextureUsage ??= {
    COPY_SRC: 1,
    COPY_DST: 2,
    TEXTURE_BINDING: 4,
    STORAGE_BINDING: 8,
    RENDER_ATTACHMENT: 16,
  };
});

describe('ProceduralBaker(Saltline 技巧 6:MRT 烘焙)', () => {
  const FRAG = BAKE_FSOUT_SNIPPET + `
  @fragment fn fs_main(in: VsOut) -> FSOut {
    return FSOut(vec4<f32>(in.uv, 0.0, 1.0), vec4<f32>(0.5, 0.5, 1.0, 1.0));
  }`;

  it('构造校验:size 范围/fragmentCode 非空/Context 已初始化', () => {
    const h = makeHarness();
    expect(() => new ProceduralBaker(h.context as never, { fragmentCode: FRAG, size: 7 })).toThrow(/size/);
    expect(() => new ProceduralBaker(h.context as never, { fragmentCode: '', size: 256 })).toThrow(/fragmentCode/);
    const uninit = { initialized: false, device: h.context.device } as unknown as Context;
    expect(() => new ProceduralBaker(uninit, { fragmentCode: FRAG })).toThrow(/initialize/);
  });

  it('bake:双 rgba16float 纹理+管线 fragment targets=2+单 pass draw(3)+一次 submit', () => {
    const h = makeHarness();
    const baker = new ProceduralBaker(h.context, { fragmentCode: FRAG, size: 128, label: 'PB.Test' });
    const out = baker.bake();
    expect(out.albedoView).toBeTruthy();
    expect(out.normalView).toBeTruthy();
    expect(h.calls.textures).toHaveLength(2);
    expect(h.calls.textures[0]!.size).toEqual([128, 128]);
    expect(h.calls.textures[0]!.usage & GPUTextureUsage.RENDER_ATTACHMENT).toBeTruthy();
    expect(h.calls.textures[0]!.usage & GPUTextureUsage.TEXTURE_BINDING).toBeTruthy();
    expect(h.calls.pipelines).toHaveLength(1);
    expect(h.calls.pipelines[0]!.targetCount).toBe(2);
    expect(h.calls.passes).toBe(1);
    expect(h.calls.draws).toBe(3); // 全屏三角
    expect(h.calls.submits).toBe(1);
    baker.destroy();
  });

  it('幂等:二次 bake 返回同视图不再建管线;destroy 后 bake 抛错;destroy 幂等', () => {
    const h = makeHarness();
    const baker = new ProceduralBaker(h.context, { fragmentCode: FRAG, size: 64 });
    const a = baker.bake();
    const passes1 = h.calls.passes;
    const b = baker.bake();
    expect(b.albedoView).toBe(a.albedoView);
    expect(h.calls.passes).toBe(passes1); // 无新 pass
    baker.destroy();
    baker.destroy(); // 幂等
    expect(() => baker.bake()).toThrow(/destroy/);
  });

  it('fsOutSnippet 与 fragmentCode 契约:结构含双 location 输出', () => {
    expect(BAKE_FSOUT_SNIPPET).toContain('@location(0) albedo');
    expect(BAKE_FSOUT_SNIPPET).toContain('@location(1) normal');
    expect(vi.fn).toBeTypeOf('function'); // vitest 环境健全性
  });
});
