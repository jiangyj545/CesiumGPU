import { beforeAll, describe, expect, it, vi } from 'vitest';
import {
  SENSOR_POST_WGSL,
  SensorPostEffect,
  applySensorGrade,
  buildColorGradingLut,
  computeAutoExposure,
  type PostFilterPreset,
} from '../src/postprocessing/ScreenSpaceEffects';
import type { Context } from '../src/renderer/Context';

/**
 * SensorPostEffect 读场景颜色（任务 C）单元测试：
 * 1. WGSL 静态结构：binding 1/2、colorTexture、textureSampleLevel(colorTexture、
 *    hasSceneColor、uv→NDC 竖直翻转、48 B 严格 vec4 uniform 布局、花括号配平；
 * 2. 旧 overlay 分支完整保留（hasSceneColor < 0.5 判定 + 原 preset 分支）；
 * 3. 记录型假 device：BGL entries（0 uniform / 1 texture float / 2 sampler filtering）、
 *    UBO size ≥ 48、1×1 黑占位纹理写入全 0；
 * 4. bindSceneColor 惰性求值：null / getter 返回 null → p2.x = 0 且绑占位纹理不抛；
 *    getter 返回真实视图 → p2.x = 1、绑定该视图，且同视图身份跨帧不重复创建 bind group；
 *    视图切换/解绑时按需重建 bind group；preset='none' / intensity<=0 早退不画；
 * 5. destroy 正确释放 UBO 与占位纹理；
 * 6. applySensorGrade 纯函数：thermal（0→深紫、1→炽白）、nightvision（G > R/B）、
 *    film（暖调 r - b > 0）、intensity 线性混合、none/0 早退、其余预设有限且受场景亮度影响；
 * 7. computeAutoExposure / buildColorGradingLut 既有行为零回归。
 */

interface BglRec {
  label: string | undefined;
  entries: GPUBindGroupLayoutEntry[];
}

interface BindGroupRec {
  label: string | undefined;
  layout: BglRec;
  entries: GPUBindGroupEntry[];
}

interface TextureRec {
  desc: GPUTextureDescriptor;
  views: { label: string | undefined; id: number }[];
  destroy: ReturnType<typeof vi.fn>;
}

interface MockHarness {
  ctx: Context;
  buffers: { label: string; size: number; destroyed: boolean; destroy: ReturnType<typeof vi.fn> }[];
  textures: TextureRec[];
  samplers: GPUSamplerDescriptor[];
  bgls: BglRec[];
  bindGroups: BindGroupRec[];
  writes: { label: string; f32: Float32Array }[];
  writeTextures: { bytesPerRow: number; rowsPerImage: number; bytes: Uint8Array }[];
  drawCalls: number[];
  encoder: GPUCommandEncoder;
}

function makeHarness(): MockHarness {
  const h: MockHarness = {
    ctx: null as unknown as Context,
    buffers: [],
    textures: [],
    samplers: [],
    bgls: [],
    bindGroups: [],
    writes: [],
    writeTextures: [],
    drawCalls: [],
    encoder: null as unknown as GPUCommandEncoder,
  };
  let viewSeq = 0;

  const device = {
    createBuffer: (desc: GPUBufferDescriptor) => {
      const b = {
        label: desc.label ?? '',
        size: desc.size,
        destroyed: false,
        destroy: vi.fn(() => {
          b.destroyed = true;
        }),
      };
      h.buffers.push(b);
      return b;
    },
    createTexture: (desc: GPUTextureDescriptor) => {
      const rec: TextureRec = { desc, views: [], destroy: vi.fn() };
      h.textures.push(rec);
      return {
        label: desc.label,
        createView: (v?: GPUTextureViewDescriptor) => {
          const view = { label: v?.label ?? `${desc.label}.View`, id: viewSeq++ };
          rec.views.push(view);
          return view;
        },
        destroy: rec.destroy,
      };
    },
    createSampler: (desc: GPUSamplerDescriptor) => {
      h.samplers.push(desc);
      return { label: desc.label };
    },
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor): BglRec => {
      const rec: BglRec = { label: d.label, entries: [...d.entries] };
      h.bgls.push(rec);
      return rec;
    },
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => ({
      label: d.label,
      bindGroupLayouts: d.bindGroupLayouts,
    }),
    createShaderModule: (d: GPUShaderModuleDescriptor) => ({ label: d.label, code: d.code }),
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => ({ label: d.label, desc: d }),
    createBindGroup: (d: GPUBindGroupDescriptor) => {
      const rec: BindGroupRec = {
        label: d.label,
        layout: d.layout as unknown as BglRec,
        entries: [...d.entries],
      };
      h.bindGroups.push(rec);
      return rec;
    },
    queue: {
      writeBuffer: (buffer: { label?: string }, _offset: number, data: BufferSource) => {
        const view = data as ArrayBufferView;
        h.writes.push({
          label: buffer?.label ?? '',
          f32: new Float32Array(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength)),
        });
      },
      writeTexture: (
        _dest: GPUImageCopyTexture,
        data: BufferSource,
        layout: GPUTexelCopyBufferLayout,
      ) => {
        const view = data as ArrayBufferView;
        h.writeTextures.push({
          bytesPerRow: layout.bytesPerRow ?? 0,
          rowsPerImage: layout.rowsPerImage ?? 0,
          bytes: new Uint8Array(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength)),
        });
      },
    },
  };

  const encoder = {
    beginRenderPass: () => ({
      setPipeline: () => undefined,
      setBindGroup: () => undefined,
      draw: (count: number) => {
        h.drawCalls.push(count);
      },
      end: () => undefined,
    }),
  };

  h.ctx = { device, preferredFormat: 'bgra8unorm' } as unknown as Context;
  h.encoder = encoder as unknown as GPUCommandEncoder;
  return h;
}

beforeAll(() => {
  const g = globalThis as unknown as Record<string, unknown>;
  g.GPUBufferUsage ??= {
    MAP_READ: 1,
    MAP_WRITE: 2,
    COPY_SRC: 4,
    COPY_DST: 8,
    INDEX: 16,
    VERTEX: 32,
    UNIFORM: 64,
    STORAGE: 128,
    INDIRECT: 256,
    QUERY_RESOLVE: 512,
  };
  g.GPUTextureUsage ??= {
    COPY_SRC: 1,
    COPY_DST: 2,
    TEXTURE_BINDING: 4,
    STORAGE_BINDING: 8,
    RENDER_ATTACHMENT: 16,
  };
  g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
});

describe('SensorPostEffect 读场景颜色（任务 C）', () => {
  it('WGSL 声明 colorTexture / colorSampler / hasSceneColor、保留 uv→NDC 翻转且花括号配平', () => {
    expect(SENSOR_POST_WGSL).toContain('colorTexture');
    expect(SENSOR_POST_WGSL).toContain('textureSampleLevel(colorTexture');
    expect(SENSOR_POST_WGSL).toContain('@binding(1)');
    expect(SENSOR_POST_WGSL).toContain('@binding(2)');
    expect(SENSOR_POST_WGSL).toContain('hasSceneColor');
    expect(SENSOR_POST_WGSL).toContain('p2: vec4<f32>');
    expect(SENSOR_POST_WGSL).toContain('1.0 - uv.y * 2.0');

    let depth = 0;
    for (const ch of SENSOR_POST_WGSL) {
      if (ch === '{') depth++;
      else if (ch === '}') depth--;
      expect(depth).toBeGreaterThanOrEqual(0);
    }
    expect(depth).toBe(0);
  });

  it('WGSL 保留旧 overlay 分支（hasSceneColor < 0.5 与原 preset 逻辑完整保留）', () => {
    expect(SENSOR_POST_WGSL).toContain('if (hasSceneColor < 0.5)');
    // 旧分支中的标志性表达式（原 thermal / nightvision / film / tiltshift / drone_osd / lut / ssao）
    expect(SENSOR_POST_WGSL).toContain('let grad = clamp(1.0 - dist * 1.15 + noise * 0.6, 0.0, 1.0);');
    expect(SENSOR_POST_WGSL).toContain('mix(vec3<f32>(0.22, 0.05, 0.35), vec3<f32>(1.0, 0.58, 0.08), grad)');
    expect(SENSOR_POST_WGSL).toContain('vec3<f32>(0.08, 0.82, 0.24) * (0.75 + 0.25 * scan + noise)');
    expect(SENSOR_POST_WGSL).toContain('return vec4<f32>(color * clamp(u.p0.w, 0.25, 4.0), alpha);');
  });

  it('记录型假 device：BGL 含 binding 0 uniform / 1 float texture / 2 filtering sampler，UBO ≥ 48 B 且占位纹理清零', () => {
    const h = makeHarness();
    const fx = new SensorPostEffect(h.ctx, { preset: 'thermal', intensity: 0.8 });
    fx.prepare();

    expect(h.buffers.length).toBe(1);
    expect(h.buffers[0].size).toBeGreaterThanOrEqual(48);
    expect(h.buffers[0].size % 16).toBe(0);

    expect(h.bgls.length).toBe(1);
    const entries = h.bgls[0].entries;
    expect(entries.length).toBe(3);
    expect(entries.find((e) => e.binding === 0)?.buffer?.type).toBe('uniform');
    expect(entries.find((e) => e.binding === 1)?.texture?.sampleType).toBe('float');
    expect(entries.find((e) => e.binding === 2)?.sampler?.type).toBe('filtering');

    // 1×1 rgba8unorm 黑占位纹理 + writeTexture 写全 0
    expect(h.textures.length).toBe(1);
    expect(h.textures[0].desc.format).toBe('rgba8unorm');
    expect(h.textures[0].desc.size).toEqual([1, 1, 1]);
    expect(h.writeTextures.length).toBe(1);
    expect([...h.writeTextures[0].bytes]).toEqual([0, 0, 0, 0]);
    expect(h.samplers.length).toBe(1);
    expect(h.samplers[0].minFilter).toBe('linear');
    expect(h.samplers[0].magFilter).toBe('linear');
  });

  it('bindSceneColor(null) 与 getter 返回 null 时 execute 不抛，p2.x = 0 且绑定占位视图', () => {
    const h = makeHarness();
    const fx = new SensorPostEffect(h.ctx, { preset: 'thermal', intensity: 0.85 });
    const target = { label: 'target' } as unknown as GPUTextureView;

    fx.bindSceneColor(null);
    expect(() => fx.execute(h.encoder, target, 1.0)).not.toThrow();
    expect(h.drawCalls.length).toBe(1);
    expect(h.writes.at(-1)!.f32.length).toBe(12);
    expect(h.writes.at(-1)!.f32[8]).toBe(0);

    fx.bindSceneColor(() => null);
    expect(() => fx.execute(h.encoder, target, 2.0)).not.toThrow();
    expect(h.drawCalls.length).toBe(2);
    expect(h.writes.at(-1)!.f32[8]).toBe(0);
    // 仍绑定占位视图，未多余重建 bind group
    expect(h.bindGroups.length).toBe(1);
    const boundTex = h.bindGroups[0].entries.find((e) => e.binding === 1)?.resource;
    expect(boundTex).toBe(h.textures[0].views[0]);
  });

  it('bindSceneColor 返回真实视图时 p2.x = 1，同视图跨帧复用 bind group，切换或解绑按需重建', () => {
    const h = makeHarness();
    const fx = new SensorPostEffect(h.ctx, { preset: 'thermal', intensity: 0.9 });
    const target = { label: 'target' } as unknown as GPUTextureView;
    const viewA = { label: 'sceneA' } as unknown as GPUTextureView;
    const viewB = { label: 'sceneB' } as unknown as GPUTextureView;

    let current: GPUTextureView | null = viewA;
    fx.bindSceneColor(() => current);

    fx.execute(h.encoder, target, 1.0);
    expect(h.writes.at(-1)!.f32[8]).toBe(1);
    const bgCountAfterA = h.bindGroups.length;
    expect(h.bindGroups.at(-1)!.entries.find((e) => e.binding === 1)?.resource).toBe(viewA);

    // 同一视图再执行一次：不重建 bind group
    fx.execute(h.encoder, target, 2.0);
    expect(h.bindGroups.length).toBe(bgCountAfterA);
    expect(h.writes.at(-1)!.f32[8]).toBe(1);

    // resize 后视图身份变化：重建 bind group 绑定 viewB
    current = viewB;
    fx.execute(h.encoder, target, 3.0);
    expect(h.bindGroups.length).toBe(bgCountAfterA + 1);
    expect(h.bindGroups.at(-1)!.entries.find((e) => e.binding === 1)?.resource).toBe(viewB);

    // 解绑（返回 null）：回退占位视图且 p2.x = 0
    current = null;
    fx.execute(h.encoder, target, 4.0);
    expect(h.bindGroups.length).toBe(bgCountAfterA + 2);
    expect(h.bindGroups.at(-1)!.entries.find((e) => e.binding === 1)?.resource).toBe(h.textures[0].views[0]);
    expect(h.writes.at(-1)!.f32[8]).toBe(0);
  });

  it('preset=none 或 intensity<=0 时 execute 早退不画，destroy 销毁 UBO 与占位纹理', () => {
    const h = makeHarness();
    const fx = new SensorPostEffect(h.ctx, { preset: 'none', intensity: 1.0 });
    const target = { label: 'target' } as unknown as GPUTextureView;

    fx.execute(h.encoder, target, 1.0);
    expect(h.drawCalls.length).toBe(0);

    fx.preset = 'thermal';
    fx.intensity = 0;
    fx.execute(h.encoder, target, 2.0);
    expect(h.drawCalls.length).toBe(0);

    fx.intensity = 0.8;
    fx.execute(h.encoder, target, 3.0);
    expect(h.drawCalls.length).toBe(1);

    fx.destroy();
    expect(h.buffers[0].destroy).toHaveBeenCalledTimes(1);
    expect(h.textures[0].destroy).toHaveBeenCalledTimes(1);
  });

  it('applySensorGrade：thermal 亮度 0→深紫、1→炽白，亮度单调变暖变亮', () => {
    const dark = applySensorGrade('thermal', [0, 0, 0], 1, 1, 0);
    const mid = applySensorGrade('thermal', [0.3, 0.3, 0.3], 1, 1, 0);
    const bright = applySensorGrade('thermal', [1, 1, 1], 1, 1, 0);

    // 暗部：深紫（蓝通道 > 红通道 > 绿通道，整体偏暗）
    expect(dark[2]).toBeGreaterThan(dark[0]);
    expect(dark[0]).toBeGreaterThan(dark[1]);
    expect(dark[2]).toBeLessThan(0.4);

    // 中亮：橙红（红通道明显主导）
    expect(mid[0]).toBeGreaterThan(0.75);
    expect(mid[0]).toBeGreaterThan(mid[2]);

    // 高亮：炽白（三通道均接近 1）
    expect(bright[0]).toBeGreaterThanOrEqual(0.95);
    expect(bright[1]).toBeGreaterThanOrEqual(0.95);
    expect(bright[2]).toBeGreaterThanOrEqual(0.9);
  });

  it('applySensorGrade：nightvision 绿通道 > 红/蓝，film 暖调（r - b > 0），none/intensity=0 保持原色', () => {
    const nv = applySensorGrade('nightvision', [0.35, 0.35, 0.35], 1, 1, 0);
    expect(nv[1]).toBeGreaterThan(nv[0] * 3);
    expect(nv[1]).toBeGreaterThan(nv[2] * 3);

    const filmMid = applySensorGrade('film', [0.5, 0.5, 0.5], 1, 1, 0);
    expect(filmMid[0] - filmMid[2]).toBeGreaterThan(0.1);

    const filmBright = applySensorGrade('film', [0.8, 0.8, 0.8], 1, 1, 0);
    expect(filmBright[0] - filmBright[2]).toBeGreaterThan(0.05);

    const passthroughNone = applySensorGrade('none', [0.2, 0.4, 0.6], 1, 1.5, 0.1);
    expect(passthroughNone).toEqual([0.2, 0.4, 0.6]);

    const passthroughZero = applySensorGrade('thermal', [0.2, 0.4, 0.6], 0, 1.5, 0.1);
    expect(passthroughZero).toEqual([0.2, 0.4, 0.6]);
  });

  it('applySensorGrade：全部预设输出有限值且响应曝光与场景亮度变化', () => {
    const presets: PostFilterPreset[] = [
      'thermal',
      'nightvision',
      'film',
      'tiltshift',
      'drone_osd',
      'cinematic_lut',
      'ssao_preview',
    ];
    for (const preset of presets) {
      const lo = applySensorGrade(preset, [0.05, 0.05, 0.05], 1, 1, 0);
      const hi = applySensorGrade(preset, [0.85, 0.85, 0.85], 1, 1, 0);
      for (let i = 0; i < 3; i++) {
        expect(Number.isFinite(lo[i])).toBe(true);
        expect(Number.isFinite(hi[i])).toBe(true);
        expect(lo[i]).toBeGreaterThanOrEqual(0);
        expect(hi[i]).toBeGreaterThanOrEqual(0);
      }
      // 亮输入与暗输入必须产生可区分输出
      const diff = Math.abs(hi[0] - lo[0]) + Math.abs(hi[1] - lo[1]) + Math.abs(hi[2] - lo[2]);
      expect(diff).toBeGreaterThan(0.2);
    }

    // cinematic_lut：暗部偏青（b > r），亮部偏橙（r > b）
    const lutDark = applySensorGrade('cinematic_lut', [0.08, 0.08, 0.08], 1, 1, 0);
    const lutBright = applySensorGrade('cinematic_lut', [0.9, 0.9, 0.9], 1, 1, 0);
    expect(lutDark[2]).toBeGreaterThan(lutDark[0]);
    expect(lutBright[0]).toBeGreaterThan(lutBright[2]);
  });

  it('既有工具 computeAutoExposure 与 buildColorGradingLut 行为零回归', () => {
    const bright = computeAutoExposure(1.5, 1.0, 0.5);
    const dark = computeAutoExposure(0.03, 1.0, 0.5);
    expect(bright).toBeLessThan(1.0);
    expect(dark).toBeGreaterThan(1.0);
    expect(computeAutoExposure(Number.NaN, 1.2, 0.5)).toBeCloseTo(1.2, 5);

    const lut = buildColorGradingLut('thermal', 8);
    expect(lut.length).toBe(8 * 8 * 8 * 4);
    const maxIdx = ((7 * 8 + 7) * 8 + 7) * 4;
    expect(lut[maxIdx]).toBe(255);
    expect(lut[maxIdx + 1]).toBe(255);
    expect(lut[maxIdx + 2]).toBe(255);

    const nv = buildColorGradingLut('nightvision', 8);
    const midIdx = ((4 * 8 + 4) * 8 + 4) * 4;
    expect(nv[midIdx + 1]).toBeGreaterThan(nv[midIdx]);
  });
});
