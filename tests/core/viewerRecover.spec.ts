import { afterEach, describe, expect, it, vi } from 'vitest';
import { Viewer } from '../../src/core/Viewer';

/**
 * viewerRecover.spec.ts — `Viewer.recover()`（设计文档 .omc/plans/w3-release-design.md §1.4 / §1.6 T2）。
 *
 * 大白话：不起真 WebGPU，用最小 DOM 桩 + 换掉 Viewer 私有 `_context` / `_scene` 的假对象，检查：
 *  - 前置守卫：`_destroyed` → `{ok:false}` 不抛；未丢设备 → `{ok:true}` 幂等 no-op；
 *  - 失败路径：`context.recreate()` 抛错 → `{ok:false,error}` 不抛，`[data-gpu-lost]` 遮罩文案改成
 *    「恢复失败，请刷新页面」；`scene.recover()` 抛错同口径；
 *  - 成功路径：遮罩移除、渲染循环重启（`_startRenderLoop` 被调）、`onRecover` 恰一次并收到 scene 的 report；
 *  - `onRecover` 回调抛错不阻断 recover（仍 `{ok:true}`，console.error 记录）；
 *  - 调用顺序：`context.recreate()` 先于 `scene.recover()`。
 *
 * 桩依赖（与实现工人对齐用）：
 *  - Viewer 私有字段：`_context`（假对象含 `deviceLost` / `recreate` / `onDeviceLost` / `destroy`）、
 *    `_scene`（假对象含 `recover` / `resize` / `camera.setAspectRatio`）、`_destroyed`；
 *  - Viewer 私有方法：`_showDeviceLostMessage()`（用来制造初始 `[data-gpu-lost]` 遮罩，模拟已丢失态）、
 *    `_startRenderLoop`（原型 spy 断言被调，不跑真循环）；
 *  - 真实执行的私有方法：`_resizeCanvas()`（依赖容器 `clientWidth/Height`、`window.innerWidth/innerHeight/devicePixelRatio`、
 *    假 scene 的 `resize`）。
 *
 * 红-proof（把哪一行实现改坏 → 本文件必红）：
 *  - `Viewer.recover` 不检查 `_destroyed`（或把 deviceLost 判在它前面）→「_destroyed 后 recover」必红；
 *  - 不判断 `!deviceLost` 就直接 recreate →「未丢时幂等 no-op」必红（recreate 被调）；
 *  - `recreate()` 失败被 rethrow 或不改遮罩文案 →「recreate 抛错」用例必红；
 *  - 成功路径不移除 `[data-gpu-lost]` 遮罩 →「成功：遮罩移除」必红；
 *  - 成功路径不调 `_startRenderLoop` →「成功：循环重启」必红；
 *  - `onRecover` 回调不加 try/catch →「回调抛错不阻断」必红（recover 会 reject）；
 *  - 先调 `scene.recover()` 再调 `context.recreate()` →「调用顺序」必红；
 *  - `scene.recover()` 抛错不转 `{ok:false}` 或仍写旧文案 →「scene.recover 抛错」必红。
 */

interface RecoverReport { recovered: string[]; needsRemount: string[]; }

type OverlayEl = {
  __overlay: true;
  style: { cssText: string };
  attrs: Set<string>;
  setAttribute: (k: string, v?: string) => void;
  textContent: string;
  parentNode: unknown;
  remove: () => void;
  removed: boolean;
};

/** 最小 DOM 桩：容器记录 `document.createElement('div')` 产生的遮罩（appendChild / remove 实时增删）。 */
function makeDomStub() {
  const overlays: OverlayEl[] = [];
  const attrsOf = (sel: string): string[] => sel.split(',').map((s) => s.trim().replace(/^\[|\]$/g, ''));
  const removeEl = (el: unknown): void => {
    const i = overlays.indexOf(el as OverlayEl);
    if (i >= 0) overlays.splice(i, 1);
    (el as OverlayEl).removed = true;
  };
  const container = {
    style: { cssText: '' },
    clientWidth: 1280,
    clientHeight: 720,
    appendChild: vi.fn((el: unknown) => {
      if ((el as { __overlay?: boolean } | null)?.__overlay) overlays.push(el as OverlayEl);
    }),
    removeChild: vi.fn((el: unknown) => removeEl(el)),
    querySelector: vi.fn((sel: string) => {
      const as = attrsOf(sel);
      return overlays.find((o) => as.some((a) => o.attrs.has(a))) ?? null;
    }),
    querySelectorAll: vi.fn((sel: string) => {
      const as = attrsOf(sel);
      return overlays.filter((o) => as.some((a) => o.attrs.has(a)));
    }),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  };
  const makeOverlay = (): OverlayEl => {
    const el: OverlayEl = {
      __overlay: true,
      style: { cssText: '' },
      attrs: new Set<string>(),
      setAttribute: (k: string) => { el.attrs.add(k); },
      textContent: '',
      parentNode: container,
      removed: false,
      remove: () => removeEl(el),
    };
    return el;
  };
  const canvas = {
    style: { cssText: '' }, width: 0, height: 0,
    addEventListener: vi.fn(), removeEventListener: vi.fn(), remove: vi.fn(),
    getContext: vi.fn(() => null),
  };
  const win = {
    innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1,
    addEventListener: vi.fn(), removeEventListener: vi.fn(),
  };
  vi.stubGlobal('document', {
    getElementById: () => container,
    createElement: (tag: string) => (tag === 'canvas' ? canvas : makeOverlay()),
  });
  vi.stubGlobal('window', win);
  vi.stubGlobal('location', { search: '' });
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} unobserve() {} });
  vi.stubGlobal('requestAnimationFrame', () => 1);
  vi.stubGlobal('cancelAnimationFrame', () => {});
  return { container, canvas, overlays };
}

/** 当前仍挂在容器里的 `[data-gpu-lost]` 遮罩列表。 */
function lostOverlays(overlays: OverlayEl[]): OverlayEl[] {
  return overlays.filter((o) => o.attrs.has('data-gpu-lost'));
}

/**
 * 造一套「真 Viewer + 假 context/scene」：Viewer 构造期用真 Context/Scene（纯 CPU，不碰 WebGPU），
 * 构造后把私有 `_context` / `_scene` 换成可控假对象。
 */
function makeHarness(opts: {
  deviceLost?: boolean;
  recreateError?: Error;
  sceneRecoverError?: Error;
  report?: RecoverReport;
} = {}) {
  const dom = makeDomStub();
  const calls: string[] = [];
  const report: RecoverReport = opts.report ?? { recovered: ['globe', 'camera'], needsRemount: ['primitives'] };
  const context = {
    deviceLost: opts.deviceLost ?? false,
    onDeviceLost: null as ((reason: string, message: string) => void) | null,
    recreate: vi.fn(async (): Promise<void> => {
      calls.push('recreate');
      if (opts.recreateError) throw opts.recreateError;
      context.deviceLost = false;
    }),
    destroy: vi.fn(),
  };
  const scene = {
    recover: vi.fn(async (): Promise<RecoverReport> => {
      calls.push('scene.recover');
      if (opts.sceneRecoverError) throw opts.sceneRecoverError;
      return report;
    }),
    resize: vi.fn(),
    camera: { setAspectRatio: vi.fn() },
  };
  const loopSpy = vi.spyOn(
    Viewer.prototype as unknown as { _startRenderLoop: () => void },
    '_startRenderLoop',
  ).mockImplementation(() => undefined);
  const viewer = new Viewer(dom.container as unknown as HTMLElement);
  const priv = viewer as unknown as {
    _context: typeof context;
    _scene: typeof scene;
    _destroyed: boolean;
    _showDeviceLostMessage: () => void;
  };
  priv._context = context;
  priv._scene = scene;
  return { viewer, priv, context, scene, dom, report, calls, loopSpy };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('Viewer.recover 前置守卫（状态 / 幂等）', () => {
  it('前置条件：_destroyed 后 recover() → {ok:false}、不抛、不调 recreate/scene.recover', async () => {
    const h = makeHarness({ deviceLost: true });
    h.priv._destroyed = true;

    const res = await h.viewer.recover();

    expect(res.ok).toBe(false);
    expect(h.context.recreate).not.toHaveBeenCalled();
    expect(h.scene.recover).not.toHaveBeenCalled();
    expect(h.loopSpy).not.toHaveBeenCalled();
  });

  it('前置条件（幂等 no-op）：未丢设备时 recover() → {ok:true}，不调 recreate/scene.recover/onRecover、不重启循环', async () => {
    const h = makeHarness({ deviceLost: false });
    const onRecover = vi.fn();
    h.viewer.onRecover = onRecover;

    const res = await h.viewer.recover();

    expect(res.ok).toBe(true);
    expect(h.context.recreate).not.toHaveBeenCalled();
    expect(h.scene.recover).not.toHaveBeenCalled();
    expect(onRecover).not.toHaveBeenCalled();
    expect(h.loopSpy).not.toHaveBeenCalled();
  });
});

describe('Viewer.recover 失败路径（遮罩文案 + 不抛）', () => {
  it('后置条件：context.recreate() 抛错 → {ok:false,error}、不抛、遮罩文案含「恢复失败，请刷新页面」、不调 scene.recover', async () => {
    const boom = new Error('recreate failed');
    const h = makeHarness({ deviceLost: true, recreateError: boom });
    h.priv._showDeviceLostMessage();
    expect(lostOverlays(h.dom.overlays)).toHaveLength(1);
    const onRecover = vi.fn();
    h.viewer.onRecover = onRecover;

    const res = await h.viewer.recover();

    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toBe(boom);
    expect(h.scene.recover).not.toHaveBeenCalled();
    expect(onRecover).not.toHaveBeenCalled();
    const texts = lostOverlays(h.dom.overlays).map((o) => o.textContent);
    expect(texts.some((t) => t.includes('恢复失败，请刷新页面'))).toBe(true);
  });

  it('后置条件：scene.recover() 抛错 → {ok:false,error}、不抛、遮罩文案含「恢复失败，请刷新页面」、不重启循环不回调', async () => {
    const boom = new Error('scene recover failed');
    const h = makeHarness({ deviceLost: true, sceneRecoverError: boom });
    h.priv._showDeviceLostMessage();
    const onRecover = vi.fn();
    h.viewer.onRecover = onRecover;

    const res = await h.viewer.recover();

    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.error).toBe(boom);
    expect(h.context.recreate).toHaveBeenCalledTimes(1);
    expect(h.scene.recover).toHaveBeenCalledTimes(1);
    expect(onRecover).not.toHaveBeenCalled();
    expect(h.loopSpy).not.toHaveBeenCalled();
    const texts = lostOverlays(h.dom.overlays).map((o) => o.textContent);
    expect(texts.some((t) => t.includes('恢复失败，请刷新页面'))).toBe(true);
  });

  it('场景重建失败后可重试（V1）：第一次 scene.recover 抛错 → {ok:false}；第二次 recover 不重复 recreate、重试成功 → {ok:true}、遮罩移除、循环重启', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const boom = new Error('scene recover failed once');
    const h = makeHarness({ deviceLost: true });
    h.priv._showDeviceLostMessage();
    h.scene.recover.mockImplementationOnce(async () => { throw boom; });
    const onRecover = vi.fn();
    h.viewer.onRecover = onRecover;

    // 第一次：设备重建成功、场景重建失败 → 失败结果 + 失败遮罩（不回调、不重启循环）
    const first = await h.viewer.recover();
    expect(first.ok).toBe(false);
    if (!first.ok) expect(first.error).toBe(boom);
    expect(h.context.deviceLost).toBe(false); // recreate 已成功（桩把 deviceLost 置 false）
    expect(h.context.recreate).toHaveBeenCalledTimes(1);
    expect(h.scene.recover).toHaveBeenCalledTimes(1);
    expect(h.loopSpy).not.toHaveBeenCalled();
    expect(onRecover).not.toHaveBeenCalled();
    expect(lostOverlays(h.dom.overlays).map((o) => o.textContent).some((t) => t.includes('恢复失败，请刷新页面'))).toBe(true);

    // 第二次：不假成功、不重复 recreate，直接重试 scene.recover（这次成功）
    const second = await h.viewer.recover();
    expect(second.ok).toBe(true);
    if (second.ok) expect(second.report).toBe(h.report);
    expect(h.context.recreate).toHaveBeenCalledTimes(1);
    expect(h.scene.recover).toHaveBeenCalledTimes(2);
    expect(lostOverlays(h.dom.overlays)).toHaveLength(0);
    expect(h.loopSpy).toHaveBeenCalledTimes(1);
    expect(onRecover).toHaveBeenCalledTimes(1);
    expect(errSpy).toHaveBeenCalledTimes(1);

    // 成功后再调 → 幂等 no-op（不再 recreate / scene.recover）
    const third = await h.viewer.recover();
    expect(third.ok).toBe(true);
    if (third.ok) expect(third.report).toEqual({ recovered: [], needsRemount: [] });
    expect(h.context.recreate).toHaveBeenCalledTimes(1);
    expect(h.scene.recover).toHaveBeenCalledTimes(2);
  });

  it('重入守卫：并发第二次 recover 返回 {ok:false} 且 recreate 只调一次、scene.recover 只调一次', async () => {
    const h = makeHarness({ deviceLost: true });
    h.priv._showDeviceLostMessage();
    const onRecover = vi.fn();
    h.viewer.onRecover = onRecover;

    const first = h.viewer.recover();          // 同步跑到第一个 await 前：_recovering = true、recreate 已发起
    const second = await h.viewer.recover();   // 进行中 → 直接失败，不重复重建
    expect(second.ok).toBe(false);
    if (!second.ok) expect(String((second.error as Error).message)).toContain('already in progress');

    const res = await first;
    expect(res.ok).toBe(true);
    expect(h.context.recreate).toHaveBeenCalledTimes(1);
    expect(h.scene.recover).toHaveBeenCalledTimes(1);
    expect(h.loopSpy).toHaveBeenCalledTimes(1);
  });
});

describe('Viewer.recover 成功路径（遮罩移除 / 循环重启 / onRecover）', () => {
  it('后置条件：recreate+scene.recover 成功 → {ok:true,report}、遮罩移除、_startRenderLoop 被调、onRecover 恰一次收到 report', async () => {
    const h = makeHarness({ deviceLost: true });
    h.priv._showDeviceLostMessage();
    expect(lostOverlays(h.dom.overlays)).toHaveLength(1);
    const onRecover = vi.fn();
    h.viewer.onRecover = onRecover;

    const res = await h.viewer.recover();

    expect(res.ok).toBe(true);
    if (res.ok) expect(res.report).toBe(h.report);
    expect(h.context.recreate).toHaveBeenCalledTimes(1);
    expect(h.scene.recover).toHaveBeenCalledTimes(1);
    // 遮罩已从容器移除（querySelectorAll + remove 实时生效）
    expect(lostOverlays(h.dom.overlays)).toHaveLength(0);
    expect(h.dom.container.querySelector('[data-gpu-lost]')).toBeNull();
    // 渲染循环重启
    expect(h.loopSpy).toHaveBeenCalledTimes(1);
    // 回调恰一次且收到 scene.recover 的 report
    expect(onRecover).toHaveBeenCalledTimes(1);
    expect(onRecover).toHaveBeenCalledWith(h.report);
  });

  it('不变量（调用顺序）：context.recreate() 先于 scene.recover()', async () => {
    const h = makeHarness({ deviceLost: true });
    h.priv._showDeviceLostMessage();

    const res = await h.viewer.recover();

    expect(res.ok).toBe(true);
    expect(h.calls).toEqual(['recreate', 'scene.recover']);
  });

  it('成功后 context.onDeviceLost 被重新绑定（_bindDeviceLostHandler 被调；绑定函数走用户回调 + 停循环 + 遮罩）', async () => {
    const h = makeHarness({ deviceLost: true });
    const bindSpy = vi.spyOn(
      Viewer.prototype as unknown as { _bindDeviceLostHandler: () => void },
      '_bindDeviceLostHandler',
    ); // 不 mock：保留真实绑定，才能断言 context.onDeviceLost 真的被赋值
    h.priv._showDeviceLostMessage();
    const onDeviceLost = vi.fn();
    h.viewer.onDeviceLost = onDeviceLost;

    const res = await h.viewer.recover();

    expect(res.ok).toBe(true);
    expect(bindSpy).toHaveBeenCalledTimes(1);
    expect(typeof h.context.onDeviceLost).toBe('function');
    // 新设备的 lost 回调可用：先调用户回调，再停循环 + 显示丢失遮罩
    h.context.onDeviceLost!('unknown', 'again');
    expect(onDeviceLost).toHaveBeenCalledWith({ reason: 'unknown', message: 'again' });
    expect(lostOverlays(h.dom.overlays).length).toBeGreaterThanOrEqual(1);
  });

  it('成功路径顺序：_resizeCanvas 先于 _startRenderLoop（画布尺寸对齐后再起循环）', async () => {
    const h = makeHarness({ deviceLost: true });
    const resizeSpy = vi.spyOn(
      Viewer.prototype as unknown as { _resizeCanvas: () => void },
      '_resizeCanvas',
    ); // 真实执行（容器桩有 clientWidth/Height）
    h.priv._showDeviceLostMessage();

    const res = await h.viewer.recover();

    expect(res.ok).toBe(true);
    expect(resizeSpy).toHaveBeenCalledTimes(1);
    expect(h.loopSpy).toHaveBeenCalledTimes(1);
    expect(resizeSpy.mock.invocationCallOrder[0]).toBeLessThan(h.loopSpy.mock.invocationCallOrder[0]);
  });

  it('后置条件：onRecover 回调抛错不阻断 recover()，仍 {ok:true}，console.error 记录，遮罩仍被移除', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const h = makeHarness({ deviceLost: true });
    h.priv._showDeviceLostMessage();
    const boom = new Error('onRecover boom');
    h.viewer.onRecover = () => { throw boom; };

    const res = await h.viewer.recover();

    expect(res.ok).toBe(true);
    if (res.ok) expect(res.report).toBe(h.report);
    expect(errSpy).toHaveBeenCalled();
    expect(lostOverlays(h.dom.overlays)).toHaveLength(0);
    expect(h.loopSpy).toHaveBeenCalledTimes(1);
  });
});
