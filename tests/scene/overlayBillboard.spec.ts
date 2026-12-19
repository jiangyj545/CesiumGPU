/**
 * overlayBillboard.spec.ts – W3 billboard（T6，OverlayPass 屏幕空间绘制）。
 *
 * 离线记录型桩（无 GPU / 无 DOM）钉死：
 *  ① 发出四边形数（`quadCount`） = 可用 billboard 数：图片就位才画、同 URL 共用纹理、
 *    加载失败 / `billboard.show=false` / DDC 窗外 / 相机背后 都不画；
 *  ② 图片异步加载：首帧跳过（未就绪），到位后触发 `onBillboardLoaded`，下一帧发出四边形；
 *  ③ 尺寸：`width/height` 覆盖图原尺寸、`scale` 再乘；`color` 作顶点色着色；
 *  ④ `setTime` 时间通路：无时钟 = 旧契约（undefined），绑定时 position / availability 按时间求值；
 *  ⑤ `destroy()` 释放全部 billboard 纹理。
 */
import { describe, expect, it, vi } from 'vitest';
import { OverlayPass, type BillboardImage } from '../../src/scene/passes/OverlayPass';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Context } from '../../src/renderer/Context';
import { Camera } from '../../src/scene/Camera';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity } from '../../src/dataSource/Entity';
import { CallbackProperty } from '../../src/dataSource/CallbackProperty';
import { TimeInterval } from '../../src/dataSource/TimeInterval';
import { TimeIntervalCollection } from '../../src/dataSource/TimeIntervalCollection';
import { DistanceDisplayCondition, HorizontalOrigin, VerticalOrigin } from '../../src/dataSource/BillboardStyle';
import { Cartesian2 } from '../../src/math/Cartesian2';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Color } from '../../src/math/Color';
import { JulianDate } from '../../src/math/JulianDate';

// node 环境无 WebGPU 运行时全局
const g = globalThis as unknown as Record<string, unknown>;
g.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };
g.GPUTextureUsage ??= { TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x2 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= { VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40, COPY_DST: 0x8, COPY_SRC: 0x4 };

const t0 = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
const at = (seconds: number): JulianDate => t0.addSeconds(seconds);

interface Harness {
  ctx: Context;
  writes: { label: string; f32: Float32Array }[];
  textures: { label: string | undefined; destroyed: boolean }[];
}

function makeHarness(): Harness {
  const h: Harness = { ctx: null as unknown as Context, writes: [], textures: [] };
  const recordWrite = (buffer: { label?: string }, data: BufferSource): void => {
    h.writes.push({ label: buffer?.label ?? '', f32: new Float32Array(data as Float32Array) });
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', size: d.size, destroy: vi.fn() }),
    createTexture: (d: GPUTextureDescriptor) => {
      const rec = { label: d.label, destroyed: false };
      h.textures.push(rec);
      return {
        label: d.label,
        createView: () => ({}),
        destroy: () => { rec.destroyed = true; },
      };
    },
    createSampler: () => ({}),
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => ({ label: d.label, entries: d.entries }),
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => {
      const rec = { label: d.label, bindGroupLayouts: d.bindGroupLayouts as unknown[] };
      return {
        bindGroupLayouts: rec.bindGroupLayouts,
        getBindGroupLayout: (i: number) => rec.bindGroupLayouts[i],
      } as unknown as GPUPipelineLayout;
    },
    createShaderModule: (d: GPUShaderModuleDescriptor) => ({ code: d.code as string, label: d.label }),
    createRenderPipeline: (d: GPURenderPipelineDescriptor) => {
      const layouts = (d.layout as unknown as { bindGroupLayouts: unknown[] }).bindGroupLayouts;
      return { label: d.label, getBindGroupLayout: (i: number) => layouts[i] } as unknown as GPURenderPipeline;
    },
    createBindGroup: () => ({}),
    queue: {
      writeBuffer: vi.fn((buffer: { label?: string }, _offset: number, data: BufferSource) => recordWrite(buffer, data)),
      writeTexture: vi.fn(),
      submit: vi.fn(),
      copyExternalImageToTexture: vi.fn(),
    },
  } as unknown as GPUDevice;
  const canvas = { width: 64, height: 64 };
  h.ctx = {
    device,
    canvas,
    preferredFormat: 'bgra8unorm',
    initialized: true,
    deviceLost: false,
    get drawingBufferWidth() { return canvas.width; },
    get drawingBufferHeight() { return canvas.height; },
    createSampler: () => ({}),
    createShaderModule: () => ({}),
    writeBuffer: (buffer: { label?: string }, _offset: number, data: BufferSource) => recordWrite(buffer, data),
    getCurrentTextureView: () => ({}),
    submit: () => {},
    resize: () => {},
  } as unknown as Context;
  return h;
}

function makeGBufferFake(): GBufferPass {
  return {
    textures: {
      albedoView: { label: 'gb.albedo' }, normalView: { label: 'gb.normal' }, worldPosView: { label: 'gb.worldPos' },
      materialView: { label: 'gb.material' }, emissiveView: { label: 'gb.emissive' }, depthView: { label: 'gb.depth' },
    },
    sampler: { label: 'gb.sampler' },
    getDepthView: () => ({ label: 'gb.depth' }),
  } as unknown as GBufferPass;
}

/** 实体 (lon 0, lat 0, h 0) 正下方 1000 m 俯视 —— 投影落在画布中心 (32, 32)。 */
function makeCamera(): Camera {
  const camera = new Camera();
  camera.setView({
    destination: { lon: 0, lat: 0, height: 1000 },
    orientation: { heading: 0, pitch: -Math.PI / 2, roll: 0 },
  });
  return camera;
}

/** 假图片：只给 width / height / close（copyExternalImageToTexture 被桩掉）。 */
function fakeImage(width: number, height: number): BillboardImage & { close: ReturnType<typeof vi.fn> } {
  return { width, height, close: vi.fn() } as unknown as BillboardImage & { close: ReturnType<typeof vi.fn> };
}

const flush = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

const SURFACE = new Cartesian3(1, 0, 0);

function makePass(
  entities: EntityCollection,
  loader: (url: string) => Promise<BillboardImage>
): { pass: OverlayPass; h: Harness } {
  const h = makeHarness();
  const pass = new OverlayPass(h.ctx, entities, makeGBufferFake(), 'bgra8unorm', null, {
    loadBillboardImage: loader,
  });
  pass.prepare();
  return { pass, h };
}

describe('① 发出四边形数 = 可用 billboard 数', () => {
  it('同 URL 共用纹理；失败 / show=false / DDC 窗外不画；异步加载后出象限', async () => {
    const warned = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const image = fakeImage(32, 16);
    const loader = vi.fn(async (url: string) => {
      if (url === 'bad.png') throw new Error('404');
      return image;
    });
    const entities = new EntityCollection();
    entities.add(new Entity({ position: SURFACE, billboard: { image: 'ok.png' } }));
    entities.add(new Entity({ position: SURFACE, billboard: { image: 'ok.png' } })); // 共用纹理
    entities.add(new Entity({ position: SURFACE, billboard: { image: 'bad.png' } }));
    entities.add(new Entity({ position: SURFACE, billboard: { image: 'ok.png', show: false } }));
    entities.add(
      new Entity({
        position: SURFACE,
        billboard: { image: 'ok.png', distanceDisplayCondition: new DistanceDisplayCondition(0, 100) }, // 1 km 窗外
      })
    );
    const { pass, h } = makePass(entities, loader);
    const camera = makeCamera();
    const onLoaded = vi.fn();
    pass.onBillboardLoaded = onLoaded;

    try {
      // 首帧：图片尚未到位 → 不画（加载在下一次微任务里发起）
      pass.updateCamera(camera);
      expect(pass.quadCount).toBe(0);

      await flush();
      expect(loader.mock.calls.map((c) => c[0]).sort()).toEqual(['bad.png', 'ok.png']);
      expect(onLoaded).toHaveBeenCalledTimes(1); // ok.png 到位一次（两份实体共用一次加载）
      expect(image.close).toHaveBeenCalledTimes(1);
      // 加载失败：告警一次（不静默），该 billboard 永不画
      expect(warned.mock.calls.filter((args) => String(args[0]).includes('bad.png'))).toHaveLength(1);

      // 第二帧：两张 ok 且可见的 billboard → 2 个四边形
      pass.updateCamera(camera);
      expect(pass.quadCount).toBe(2);
      pass.updateCamera(camera);
      expect(loader).toHaveBeenCalledTimes(2); // 失败的 URL 不重试
      expect(warned.mock.calls.filter((args) => String(args[0]).includes('bad.png'))).toHaveLength(1);

      // 纹理只创建一次（同 URL 缓存）
      const billboardTextures = h.textures.filter((t) => (t.label ?? '').startsWith('Overlay.Billboard'));
      expect(billboardTextures).toHaveLength(1);

      // destroy 释放 billboard 纹理
      pass.destroy();
      expect(billboardTextures[0].destroyed).toBe(true);
    } finally {
      warned.mockRestore();
    }
  });

  it('加载失败告警：URL 去 query / data URI 只留前缀 / 限长；失败条目也计入容量淘汰', async () => {
    const warned = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const secretUrl = `https://cdn.example.com/${'x'.repeat(120)}.png?token=SECRET`;
    const dataUrl = `data:image/png;base64,${'A'.repeat(5000)}`;
    const loader = vi.fn(async (): Promise<BillboardImage> => {
      throw new Error('404');
    });
    const entities = new EntityCollection();
    entities.add(new Entity({ position: SURFACE, billboard: { image: secretUrl } }));
    entities.add(new Entity({ position: SURFACE, billboard: { image: dataUrl } }));
    const { pass } = makePass(entities, loader);
    try {
      pass.updateCamera(makeCamera());
      await flush();
      const messages = warned.mock.calls.map((c) => String(c[0]));
      const secretMsg = messages.find((m) => m.includes('cdn.example.com')) ?? '';
      expect(secretMsg).not.toContain('SECRET');
      expect(secretMsg).toContain('...');
      const dataMsg = messages.find((m) => m.includes('data:image/png')) ?? '';
      expect(dataMsg).toContain('data URI, 5022 chars');
      expect(dataMsg).not.toContain('A'.repeat(50));
      // URL 摘要（消息去掉固定前缀后）不超过 80 字符
      const prefix = '[OverlayPass] billboard image load failed, quad stays hidden: ';
      expect(secretMsg.startsWith(prefix)).toBe(true);
      expect(secretMsg.length - prefix.length).toBeLessThanOrEqual(80);

      // 容量淘汰：失败条目同样可被淘汰（Map 总条目上限 = LABEL_CACHE_LIMIT 128）
      const internal = pass as unknown as {
        _getOrCreateBillboard(u: string): unknown;
        _billboards: Map<string, { state: string }>;
      };
      for (let i = 0; i < 130; i++) internal._getOrCreateBillboard(`fail-${i}.png`);
      await flush();
      internal._getOrCreateBillboard('fail-last.png');
      await flush();
      expect(internal._billboards.size).toBeLessThanOrEqual(128);
      expect(internal._billboards.size).toBeGreaterThan(0);
      pass.destroy();
    } finally {
      warned.mockRestore();
    }
  });

  it('相机背后的 billboard 不画；移到相机前方（地表）才画', async () => {
    const image = fakeImage(16, 16);
    const entities = new EntityCollection();
    // 相机在地表上方 1000 m 俯视；实体在相机上方 500 m（背后）
    const behind = new Entity({
      position: new Cartesian3(1 + 1500 / 6378137, 0, 0),
      billboard: { image: 'a.png' },
    });
    entities.add(behind);
    const { pass } = makePass(entities, async () => image);
    const camera = makeCamera();
    pass.updateCamera(camera);
    await flush();
    pass.updateCamera(camera);
    expect(pass.quadCount).toBe(0); // 背后（w ≤ 0）

    behind.position = SURFACE;
    pass.updateCamera(camera); // 首次可见才发起图片加载
    await flush();
    pass.updateCamera(camera);
    expect(pass.quadCount).toBe(1);
  });
});

describe('② 尺寸 / 锚点 / 着色', () => {
  it('width/height 覆盖原尺寸、scale 再乘；color 写进顶点色；CENTER 锚点居中', async () => {
    const image = fakeImage(32, 16);
    const entities = new EntityCollection();
    entities.add(
      new Entity({
        position: SURFACE,
        billboard: {
          image: 'sized.png',
          width: 20,
          height: 10,
          scale: 2,
          color: new Color(0, 1, 0, 1),
        },
      })
    );
    const { pass, h } = makePass(entities, async () => image);
    const camera = makeCamera();
    pass.updateCamera(camera);
    await flush();
    h.writes.length = 0;
    pass.updateCamera(camera);
    expect(pass.quadCount).toBe(1);

    const vbo = h.writes.filter((w) => w.label === 'Overlay.VBO');
    expect(vbo.length).toBeGreaterThan(0);
    const s = vbo[vbo.length - 1].f32;
    // 顶点布局 [px, py, u, v, r, g, b, a, depth]
    const quadWidth = s[18] - s[0];
    const quadHeight = s[19] - s[1];
    expect(quadWidth).toBeCloseTo(40, 9);   // width 20 × scale 2
    expect(quadHeight).toBeCloseTo(20, 9);  // height 10 × scale 2
    expect(s[4]).toBe(0); expect(s[5]).toBe(1); expect(s[6]).toBe(0); expect(s[7]).toBe(1);
    // CENTER 锚点：quad 中心 = 投影点 (32, 32)
    expect((s[0] + s[18]) / 2).toBeCloseTo(32, 6);
    expect((s[1] + s[19]) / 2).toBeCloseTo(32, 6);
  });

  it('缺省 width/height 取图片原尺寸；pixelOffset 叠加；origin 九宫锚点', async () => {
    const image = fakeImage(32, 16);
    const entities = new EntityCollection();
    entities.add(
      new Entity({
        position: SURFACE,
        billboard: {
          image: 'native.png',
          pixelOffset: new Cartesian2(10, -4),
          horizontalOrigin: HorizontalOrigin.LEFT,
          verticalOrigin: VerticalOrigin.TOP,
        },
      })
    );
    const { pass, h } = makePass(entities, async () => image);
    const camera = makeCamera();
    pass.updateCamera(camera);
    await flush();
    h.writes.length = 0;
    pass.updateCamera(camera);
    expect(pass.quadCount).toBe(1);
    const vbo = h.writes.filter((w) => w.label === 'Overlay.VBO');
    const s = vbo[vbo.length - 1].f32;
    expect(s[18] - s[0]).toBeCloseTo(32, 9);
    expect(s[19] - s[1]).toBeCloseTo(16, 9);
    // LEFT/TOP：quad 中心 = 锚点 + (∓width/2, +height/2) + pixelOffset
    expect((s[0] + s[18]) / 2).toBeCloseTo(32 - 16 + 10, 6);
    expect((s[1] + s[19]) / 2).toBeCloseTo(32 + 8 - 4, 6);
  });
});

describe('③ setTime 时间通路与 availability', () => {
  it('未设时间 = undefined（旧契约）；绑定时 position 回调收到 JulianDate；availability 显隐', async () => {
    const image = fakeImage(8, 8);
    const seen: unknown[] = [];
    const entities = new EntityCollection();
    const availability = new TimeIntervalCollection();
    availability.addInterval(new TimeInterval({ start: at(10), stop: at(20) }));
    const moving = new Entity({
      position: new CallbackProperty((time?: unknown) => {
        seen.push(time);
        return SURFACE;
      }),
      billboard: { image: 'p.png' },
      availability,
    });
    entities.add(moving);
    const { pass } = makePass(entities, async () => image);
    const camera = makeCamera();

    // 未设时间：回调收到 undefined；availability 不判定 → 画
    pass.updateCamera(camera);
    await flush();
    pass.updateCamera(camera);
    expect(pass.quadCount).toBe(1);
    expect(seen.length).toBeGreaterThan(0);
    for (const t of seen) expect(t).toBeUndefined();

    // 区间外 → 不画，且不采样位置
    const before = seen.length;
    pass.setTime(at(5));
    pass.updateCamera(camera);
    expect(pass.quadCount).toBe(0);
    expect(seen.length).toBe(before);

    // 区间内 → 画，回调收到同一个 JulianDate
    const t = at(15);
    pass.setTime(t);
    pass.updateCamera(camera);
    expect(pass.quadCount).toBe(1);
    expect(seen[seen.length - 1]).toBe(t);

    // setTime(null) 解除 → 回到未绑定行为：渲染且回调收到 undefined
    pass.setTime(null);
    pass.updateCamera(camera);
    expect(pass.quadCount).toBe(1);
    expect(seen[seen.length - 1]).toBeUndefined();
  });
});
