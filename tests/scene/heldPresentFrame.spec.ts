import { afterEach, describe, expect, it, vi } from 'vitest';
import { Scene } from '../../src/scene/Scene';
import type { Context } from '../../src/renderer/Context';

/**
 * heldPresentFrame.spec.ts — Scene「保持帧」留存 / 重放（第四波 W4，Viewer GPU 背压门控跳帧时用）。
 *
 * 大白话：GPU 忙不过来时 Viewer 会跳过一些帧不重新画，但浏览器要求每个 rAF 都拿到一张画布帧，否则
 * 会把 rAF 节流到 ~30 ms 一拍。所以让引擎每画完一帧都「复印」一份存起来（拷进内部纹理），跳帧的
 * rAF 把复印件原样拷回画布。这里用记录型假 device 检查：缺省不开 → 零纹理零拷贝；开了 → 每帧恰好
 * 一次「交换链 → 保持帧」拷贝、尺寸 / 格式 / usage 正确；重放恰好一次「保持帧 → 交换链」+ 一次提交、
 * 不跑任何 pass；尺寸变了重建；拷贝被校验拒绝 → 停用 + 只告警一次；关闭 / 销毁释放纹理。
 *
 * 六属性：
 *  - 状态：保持帧纹理 ∈ {无, 有(尺寸 w×h)}；`hasHeldPresentFrame` 与之一致；
 *  - 转移：retain(false)→(true) 后首帧建立纹理并拷贝；(true)→(false) 释放；校验失败 → 停用（终态）；
 *  - 前置条件：`presentHeldFrame` 需要已有同尺寸保持帧且未停用 / 未销毁 / 设备未丢；
 *  - 后置条件：render 开启留存时每帧恰 1 次 copyTextureToTexture(交换链视图 → 保持帧)；
 *    presentHeldFrame 成功时恰 1 个 encoder、0 个 render pass、1 次 copy、1 次 submit；
 *  - 不变量：缺省（未开启）时 render 的命令迹与引入前相同（0 次 copyTextureToTexture、0 个 HeldPresent 纹理）；
 *  - 活性：停用后后续调用立即返回 false（不抛、不卡）。
 *
 * 红-proof 变异点（src/scene/Scene.ts）：
 *  - `retainPresentFrame(true)` 不置 `_retainPresentFrame` → 「开启后每帧拷贝」red；
 *  - `_retainHeldPresent` 拷贝方向反了（保持帧 → 交换链）→ 源 / 目标身份断言 red；
 *  - `presentHeldFrame` 不判断尺寸直接拷 → 「尺寸变了先释放」red；
 *  - 校验错误不停用（或逐帧 warn）→ 「停用 + 只告警一次」red；
 *  - 关闭 / 销毁不释放纹理 → destroy 断言 red；
 *  - 缺省就把 `_retainPresentFrame` 置 true → 「缺省零拷贝」red。
 */

// node 环境无 WebGPU 全局（Scene 保持帧路径用 GPUTextureUsage；先例 modelRtcPrecision / drawPathCpu）。
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { MAP_READ: 0x01, COPY_SRC: 0x04, COPY_DST: 0x08, INDEX: 0x10, VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, QUERY_RESOLVE: 0x200 };
g.GPUTextureUsage ??= { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10 };
g.GPUMapMode ??= { READ: 0x01, WRITE: 0x02 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };

interface CopyRec { source: unknown; dest: unknown; size: number[] }
interface EncoderRec { renderPasses: number; copies: CopyRec[] }
interface TexRec { label: string | undefined; size: number[]; format: string; usage: number; destroy: ReturnType<typeof vi.fn>; width: number; height: number }

interface Harness {
  scene: Scene;
  canvas: { width: number; height: number; clientWidth: number; clientHeight: number };
  encoders: EncoderRec[];
  textures: TexRec[];
  texs: unknown[];
  submit: ReturnType<typeof vi.fn>;
  /** 校验错误作用域：下一次 popErrorScope 的结果（null = 无错）。 */
  nextPop: unknown;
  warn: ReturnType<typeof vi.spyOn>;
  frame(opts?: { temporal?: boolean }): EncoderRec;
  heldTex(): TexRec | undefined;
  settle(): Promise<void>;
}

function makeHarness(): Harness {
  const canvas = { width: 320, height: 240, clientWidth: 320, clientHeight: 240 };
  const encoders: EncoderRec[] = [];
  const textures: TexRec[] = [];
  const texs: unknown[] = [];
  const h: Partial<Harness> = { nextPop: null };
  const passStub = {
    setPipeline: vi.fn(), setComputePipeline: vi.fn(), setBindGroup: vi.fn(), setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(), draw: vi.fn(), drawIndexed: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn(),
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor): GPUBuffer => ({
      label: d.label, destroy: vi.fn(), mapAsync: vi.fn(() => Promise.resolve()),
      getMappedRange: () => new ArrayBuffer(16), unmap: vi.fn(),
    } as unknown as GPUBuffer),
    createTexture: (d: GPUTextureDescriptor): GPUTexture => {
      const size = Array.isArray(d.size) ? (d.size as number[]) : [d.size as number, 1, 1];
      const rec: TexRec = { label: d.label, size, format: d.format, usage: d.usage, destroy: vi.fn(), width: size[0], height: size[1] };
      textures.push(rec);
      (rec as unknown as { createView: () => unknown }).createView = () => ({});
      return rec as unknown as GPUTexture;
    },
    createShaderModule: vi.fn(() => ({})),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createRenderPipeline: (d: GPURenderPipelineDescriptor): GPURenderPipeline =>
      ({ label: d.label, getBindGroupLayout: () => ({}) } as unknown as GPURenderPipeline),
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createSampler: vi.fn(() => ({})),
    pushErrorScope: vi.fn(),
    popErrorScope: vi.fn(() => {
      const r = h.nextPop;
      h.nextPop = null;
      return Promise.resolve(r);
    }),
    createCommandEncoder: (): GPUCommandEncoder => {
      const rec: EncoderRec = { renderPasses: 0, copies: [] };
      encoders.push(rec);
      return {
        beginRenderPass: () => { rec.renderPasses++; return passStub; },
        beginComputePass: () => passStub,
        copyTextureToTexture: vi.fn((s: GPUImageCopyTexture, d: GPUImageCopyTexture, size: Iterable<number>) => {
          rec.copies.push({ source: s.texture, dest: d.texture, size: [...size] });
        }),
        copyBufferToBuffer: vi.fn(),
        copyTextureToBuffer: vi.fn(),
        resolveQuerySet: vi.fn(),
        finish: () => ({}),
      } as unknown as GPUCommandEncoder;
    },
    queue: { writeBuffer: vi.fn(), writeTexture: vi.fn(), submit: vi.fn(), copyExternalImageToTexture: vi.fn() },
  };
  const submit = vi.fn();
  let currentTex: unknown = null;
  let viewTaken = false;
  const context = {
    device, canvas, preferredFormat: 'bgra8unorm', initialized: true, deviceLost: false,
    get drawingBufferWidth() { return canvas.width; },
    get drawingBufferHeight() { return canvas.height; },
    createSampler: () => ({}), createShaderModule: () => ({}), writeBuffer: () => {},
    // 同一帧语义：getCurrentTextureView() 开一张新纹理，紧随其后的 getCurrentTexture() 返回同一张
    //（规范：同一帧内重复取返回同一纹理）；没有先取 view 的 getCurrentTexture()（presentHeldFrame）开新的一张。
    getCurrentTextureView: () => { currentTex = { __tex: texs.length }; texs.push(currentTex); viewTaken = true; return { __viewOf: currentTex }; },
    getCurrentTexture: () => {
      if (viewTaken && currentTex) { viewTaken = false; return currentTex; }
      currentTex = { __tex: texs.length }; texs.push(currentTex); return currentTex;
    },
    submit,
    resize: () => {},
  } as unknown as Context;
  const scene = new Scene(context);
  return {
    scene, canvas, encoders, textures, texs, submit,
    get nextPop() { return h.nextPop; },
    set nextPop(v: unknown) { h.nextPop = v; },
    warn: vi.spyOn(console, 'warn').mockImplementation(() => undefined),
    frame: (opts?: { temporal?: boolean }) => {
      const before = encoders.length;
      scene.render(opts);
      const created = encoders.length - before;
      if (created !== 1) throw new Error(`Scene.render() 应恰好建 1 个 command encoder，收到 ${created}`);
      return encoders[before]!;
    },
    heldTex: () => textures.filter((t) => t.label === 'Scene.HeldPresent').pop(),
    settle: async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); },
  } as Harness;
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('Scene 保持帧：缺省零回归', () => {
  it('不变量：未开启时 render 零 copyTextureToTexture、零 HeldPresent 纹理；hasHeldPresentFrame=false；presentHeldFrame 返回 false 且不建 encoder', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    for (let i = 0; i < 3; i++) expect(h.frame().copies).toEqual([]);
    expect(h.heldTex()).toBeUndefined();
    expect(h.scene.hasHeldPresentFrame).toBe(false);
    const encBefore = h.encoders.length;
    const submitsBefore = h.submit.mock.calls.length;
    expect(h.scene.presentHeldFrame()).toBe(false);
    expect(h.encoders.length).toBe(encBefore);
    expect(h.submit.mock.calls.length).toBe(submitsBefore);
    expect(h.warn).not.toHaveBeenCalled();
    h.scene.destroy();
  });
});

describe('Scene 保持帧：开启后的留存与重放', () => {
  it('后置条件：开启后每帧恰 1 次「交换链视图 → HeldPresent 纹理」拷贝，尺寸 = 画布后备缓冲、格式 = 交换链格式、usage = COPY_DST|COPY_SRC', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    h.scene.retainPresentFrame(true);
    expect(h.scene.hasHeldPresentFrame).toBe(false); // 还没画过：无保持帧
    const e1 = h.frame();
    expect(e1.copies).toHaveLength(1);
    const tex = h.heldTex();
    expect(tex).toBeDefined();
    expect(tex!.size).toEqual([320, 240, 1]);
    expect(tex!.format).toBe('bgra8unorm');
    expect(tex!.usage).toBe(0x01 | 0x02);
    // 源 = 本帧 render 内 getCurrentTexture() 返回的交换链纹理（最后一个 token）；目标 = 保持帧纹理
    expect(e1.copies[0]!.source).toBe(h.texs[h.texs.length - 1]);
    expect(e1.copies[0]!.dest).toBe(tex);
    expect(e1.copies[0]!.size).toEqual([320, 240, 1]);
    expect(h.scene.hasHeldPresentFrame).toBe(true);
    const e2 = h.frame();
    expect(e2.copies).toHaveLength(1);
    expect(e2.copies[0]!.source).toBe(h.texs[h.texs.length - 1]);
    expect(e2.copies[0]!.dest).toBe(tex); // 同尺寸复用同一张纹理
    expect(h.textures.filter((t) => t.label === 'Scene.HeldPresent')).toHaveLength(1);
    h.scene.destroy();
  });

  it('presentHeldFrame：恰 1 个 encoder、0 个 render pass、1 次「保持帧 → 新交换链视图」拷贝、1 次 submit；返回 true；不产生 GPU 计时样本', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    h.scene.retainPresentFrame(true);
    h.frame();
    const tex = h.heldTex()!;
    const texsBefore = h.texs.length;
    const encBefore = h.encoders.length;
    const submitBefore = h.submit.mock.calls.length;
    expect(h.scene.presentHeldFrame()).toBe(true);
    expect(h.encoders.length).toBe(encBefore + 1);
    const e = h.encoders[encBefore]!;
    expect(e.renderPasses).toBe(0);
    expect(e.copies).toHaveLength(1);
    expect(e.copies[0]!.source).toBe(tex);
    expect(e.copies[0]!.dest).toBe(h.texs[texsBefore]); // 重放时自己取了当前交换链纹理
    expect(h.texs.length).toBe(texsBefore + 1);
    expect(h.submit.mock.calls.length).toBe(submitBefore + 1);
    expect(h.scene.gpuFrameSamples).toEqual([]);
    h.scene.destroy();
  });

  it('转移：尺寸变了 → 旧保持帧纹理销毁、按新尺寸重建；重建前的 presentHeldFrame 返回 false 并释放', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    h.scene.retainPresentFrame(true);
    h.frame();
    const tex1 = h.heldTex()!;
    h.canvas.width = 640;
    h.canvas.height = 360;
    expect(h.scene.presentHeldFrame()).toBe(false); // 尺寸不同不能拷 → 释放
    expect(tex1.destroy).toHaveBeenCalledTimes(1);
    expect(h.scene.hasHeldPresentFrame).toBe(false);
    const e = h.frame();
    const tex2 = h.heldTex()!;
    expect(tex2).not.toBe(tex1);
    expect(tex2.size).toEqual([640, 360, 1]);
    expect(e.copies[0]!.dest).toBe(tex2);
    expect(e.copies[0]!.size).toEqual([640, 360, 1]);
    h.scene.destroy();
  });

  it('只留存显示帧：render({ temporal: false })（SensorCam 非显示采集）不覆盖保持帧、不编码留存拷贝', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    h.scene.retainPresentFrame(true);
    const e1 = h.frame();
    expect(e1.copies).toHaveLength(1); // 显示帧：留存
    const e2 = h.frame({ temporal: false });
    expect(e2.copies, 'temporal:false 不得覆盖保持帧').toEqual([]);
    const e3 = h.frame();
    expect(e3.copies).toHaveLength(1);
    expect(e3.copies[0]!.dest).toBe(h.heldTex());
    // 红-proof 变异点：去掉 Scene 里的 `&& temporal` 守卫 → e2.copies 长度 1、断言红。
    h.scene.destroy();
  });

  it('转移：retainPresentFrame(false) 释放纹理、之后 render 不再拷贝；销毁场景释放纹理', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    h.scene.retainPresentFrame(true);
    h.frame();
    const tex = h.heldTex()!;
    h.scene.retainPresentFrame(false);
    expect(tex.destroy).toHaveBeenCalledTimes(1);
    expect(h.scene.hasHeldPresentFrame).toBe(false);
    expect(h.frame().copies).toEqual([]);
    h.scene.retainPresentFrame(true);
    h.frame();
    const tex2 = h.heldTex()!;
    h.scene.destroy();
    expect(tex2.destroy).toHaveBeenCalledTimes(1);
    expect(h.scene.presentHeldFrame()).toBe(false); // 销毁后 no-op
  });
});

describe('Scene 保持帧：错误停用（不变量 / 活性）', () => {
  it('留存拷贝被校验拒绝 → 停用 + 释放纹理 + console.warn 恰一次；之后 render 不再拷贝、presentHeldFrame 立即 false', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    h.scene.retainPresentFrame(true);
    h.nextPop = { message: 'copyTextureToTexture: usage missing COPY_SRC' };
    const e1 = h.frame();
    expect(e1.copies).toHaveLength(1); // 出错的那一帧还是编码了拷贝（错误由作用域接住）
    await h.settle();
    expect(h.warn).toHaveBeenCalledTimes(1);
    expect(String(h.warn.mock.calls[0][0])).toContain('保持帧已停用');
    expect(h.heldTex()!.destroy).toHaveBeenCalledTimes(1);
    expect(h.scene.hasHeldPresentFrame).toBe(false);
    const e2 = h.frame();
    expect(e2.copies).toEqual([]);
    expect(h.scene.presentHeldFrame()).toBe(false);
    expect(h.warn).toHaveBeenCalledTimes(1); // 不逐帧刷
    h.scene.destroy();
  });

  it('重放拷贝被校验拒绝 → 停用 + 告警一次；返回值（提交前无法得知）为 true 但之后恒 false', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    h.scene.retainPresentFrame(true);
    h.frame();
    h.nextPop = { message: 'copyTextureToTexture: usage missing COPY_DST' };
    h.scene.presentHeldFrame();
    await h.settle();
    expect(h.warn).toHaveBeenCalledTimes(1);
    expect(h.scene.hasHeldPresentFrame).toBe(false);
    expect(h.scene.presentHeldFrame()).toBe(false);
    expect(h.warn).toHaveBeenCalledTimes(1);
    h.scene.destroy();
  });

  it('同步异常（createTexture 抛错）→ 停用并告警一次，render 不抛', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    const ctx = (h.scene as unknown as { _context: { device: { createTexture: unknown } } })._context;
    const orig = ctx.device.createTexture as (d: GPUTextureDescriptor) => GPUTexture;
    ctx.device.createTexture = (d: GPUTextureDescriptor) => {
      if (d.label === 'Scene.HeldPresent') throw new Error('oom');
      return orig(d);
    };
    h.scene.retainPresentFrame(true);
    const e = h.frame(); // 不抛
    expect(e.copies).toEqual([]);
    expect(h.warn).toHaveBeenCalledTimes(1);
    expect(h.scene.hasHeldPresentFrame).toBe(false);
    h.scene.destroy();
  });

  it('recover 重置保持帧停用位：旧设备的校验失败不连坐新设备（recover 后重新留存可再建纹理并拷贝）', async () => {
    // 红-proof 变异点：删 `_releaseGpu` 里的 `this._heldPresentBroken = false;` → recover 后首帧不再拷贝，红。
    const h = makeHarness();
    await h.scene.initialize();
    h.scene.retainPresentFrame(true);
    h.nextPop = { message: 'copyTextureToTexture: usage missing COPY_SRC' };
    h.frame();
    await h.settle();
    expect(h.warn).toHaveBeenCalledTimes(1);
    expect(h.scene.hasHeldPresentFrame).toBe(false);
    await h.scene.recover();
    h.scene.retainPresentFrame(true);
    const e = h.frame();
    expect(e.copies).toHaveLength(1);
    expect(h.scene.hasHeldPresentFrame).toBe(true);
    h.scene.destroy();
  });

  it('设备丢失 / 已销毁：hasHeldPresentFrame=false、presentHeldFrame false', async () => {
    const h = makeHarness();
    await h.scene.initialize();
    h.scene.retainPresentFrame(true);
    h.frame();
    const ctx = (h.scene as unknown as { _context: { deviceLost: boolean } })._context;
    ctx.deviceLost = true;
    expect(h.scene.hasHeldPresentFrame).toBe(false);
    expect(h.scene.presentHeldFrame()).toBe(false);
    h.scene.destroy();
  });
});
