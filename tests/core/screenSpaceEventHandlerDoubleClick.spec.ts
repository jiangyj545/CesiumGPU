/**
 * screenSpaceEventHandlerDoubleClick.spec.ts – 双击判定回归：
 * LEFT_DOUBLE_CLICK 需同时满足「两次 LEFT_CLICK 间隔 < 500 ms」与
 * 「两次点击位置相距 < 4 px」。
 *
 * 背景（2026-11-24）：旧实现只比时间不比位置——DrawHandler 画线/画面时快速
 * 连点两个相距很远的点（实测 134 px / 134 ms）被判成双击，`_finish()` 抢在
 * 异步拾取之前执行，顶点不足时取消草稿、首顶点丢失。
 *
 * 环境为 node（vitest.config.ts，无 DOM）：用最小 EventTarget 桩记录
 * addEventListener 注册的监听器，由用例直接派发鼠标 / 触摸事件；
 * `performance.now` 经 vi.spyOn 接可控时钟。两个边界都是严格不等式
 * （距离恰好 4 px、间隔恰好 500 ms 都不算双击），与 LEFT_CLICK 的
 * 「位移 < 4 px 且按压 < 500 ms」同款。
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ScreenSpaceEventHandler,
  type ScreenSpaceEventType,
  type ScreenSpacePosition,
} from '../../src/core/ScreenSpaceEventHandler';

/** 可控时钟（performance.now 的返回值，ms）。 */
let now = 1000;

/** 最小 EventTarget 桩：按类型记录监听器，供用例同步派发。 */
class FakeTarget {
  private readonly _byType = new Map<string, Set<EventListener>>();

  addEventListener(type: string, listener: EventListener): void {
    let listeners = this._byType.get(type);
    if (!listeners) {
      listeners = new Set();
      this._byType.set(type, listeners);
    }
    listeners.add(listener);
  }

  removeEventListener(type: string, listener: EventListener): void {
    const listeners = this._byType.get(type);
    if (listeners) listeners.delete(listener);
  }

  /** 向该类型的全部监听器派发一个事件（按注册顺序，同步）。 */
  dispatch(type: string, event: object): void {
    for (const listener of this._byType.get(type) ?? []) listener(event as Event);
  }
}

/** MouseEvent 最小形状（handler 只读 button / clientX / clientY）。 */
function mouseEvent(button: number, clientX: number, clientY: number): object {
  return { button, clientX, clientY, preventDefault: () => undefined };
}

/** Touch 最小形状。 */
const touch = (clientX: number, clientY: number) => ({ clientX, clientY });

/** 搭 handler：canvas 桩（rect 原点 0,0 → canvas 坐标 = client 坐标）+ window 桩。 */
function makeHarness() {
  const canvas = Object.assign(new FakeTarget(), {
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
  });
  const windowStub = new FakeTarget();
  vi.stubGlobal('window', windowStub); // mousemove / mouseup 监听在 window 上

  const sequence: ScreenSpaceEventType[] = [];
  const clicks: ScreenSpacePosition[] = [];
  const doubleClicks: ScreenSpacePosition[] = [];
  const record =
    (type: ScreenSpaceEventType, into?: ScreenSpacePosition[]) =>
    (p: ScreenSpacePosition): void => {
      sequence.push(type);
      if (into) into.push(p);
    };

  const handler = new ScreenSpaceEventHandler(canvas as unknown as HTMLCanvasElement);
  handler.setInputAction(record('LEFT_DOWN'), 'LEFT_DOWN');
  handler.setInputAction(record('LEFT_UP'), 'LEFT_UP');
  handler.setInputAction(record('LEFT_CLICK', clicks), 'LEFT_CLICK');
  handler.setInputAction(record('LEFT_DOUBLE_CLICK', doubleClicks), 'LEFT_DOUBLE_CLICK');

  /** 鼠标单击：canvas 按下 → 时钟前进 pressMs → window 抬起（落点横向偏移 driftPx）。 */
  const click = (x: number, y: number, pressMs = 0, driftPx = 0): void => {
    canvas.dispatch('mousedown', mouseEvent(0, x, y));
    now += pressMs;
    windowStub.dispatch('mouseup', mouseEvent(0, x + driftPx, y));
  };
  /** 单指轻触：touchstart（1 指）→ 时钟前进 pressMs → touchend（手指全部抬起）。 */
  const tap = (x: number, y: number, pressMs = 0): void => {
    canvas.dispatch('touchstart', { touches: [touch(x, y)] });
    now += pressMs;
    canvas.dispatch('touchend', { touches: [], changedTouches: [touch(x, y)] });
  };
  return { handler, sequence, clicks, doubleClicks, click, tap };
}

describe('ScreenSpaceEventHandler 双击判定（时间 + 位置）', () => {
  beforeEach(() => {
    now = 1000;
    vi.spyOn(performance, 'now').mockImplementation(() => now);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('① 同一点两次点击、间隔 200 ms → 恰好 1 次 LEFT_DOUBLE_CLICK', () => {
    const h = makeHarness();
    h.click(120, 80);
    now += 200;
    h.click(120, 80);
    expect(h.clicks).toHaveLength(2);
    expect(h.doubleClicks).toHaveLength(1);
    expect(h.doubleClicks[0]).toEqual({ x: 120, y: 80 }); // 载荷 = 第二次点击的位置
    // 双击不吞第二次 LEFT_CLICK：两次 click 照发，再追加一次 double click。
    expect(h.sequence).toEqual([
      'LEFT_DOWN', 'LEFT_UP', 'LEFT_CLICK',
      'LEFT_DOWN', 'LEFT_UP', 'LEFT_CLICK', 'LEFT_DOUBLE_CLICK',
    ]);
  });

  it.each([
    { apartPx: 100, gapMs: 150 }, // 任务书用例
    { apartPx: 134, gapMs: 134 }, // DrawHandler 实测复现值
  ])(
    '② 相距 $apartPx px、间隔 $gapMs ms → 不发 LEFT_DOUBLE_CLICK，两次 LEFT_CLICK 照发',
    ({ apartPx, gapMs }) => {
      const h = makeHarness();
      h.click(100, 100);
      now += gapMs;
      h.click(100 + apartPx, 100);
      expect(h.doubleClicks).toHaveLength(0);
      expect(h.clicks).toHaveLength(2);
      expect(h.clicks).toEqual([{ x: 100, y: 100 }, { x: 100 + apartPx, y: 100 }]);
    }
  );

  it('远点点击后「上一次点击」被更新：第三次贴近第二次且在间隔内 → 与第二次配成双击', () => {
    const h = makeHarness();
    h.click(100, 100);
    now += 100;
    h.click(300, 100); // 距第一次 200 px → 不配对
    expect(h.doubleClicks).toHaveLength(0);
    now += 100;
    h.click(302, 101); // 距第二次 √(2²+1²) ≈ 2.24 px < 4 → 配对
    expect(h.clicks).toHaveLength(3);
    expect(h.doubleClicks).toHaveLength(1);
    expect(h.doubleClicks[0]).toEqual({ x: 302, y: 101 });
  });

  it('③ 同一点两次点击、间隔 800 ms → 不发 LEFT_DOUBLE_CLICK，两次 LEFT_CLICK 照发', () => {
    const h = makeHarness();
    h.click(120, 80);
    now += 800;
    h.click(120, 80);
    expect(h.doubleClicks).toHaveLength(0);
    expect(h.clicks).toHaveLength(2);
  });

  describe('④ 容差边界（均为严格小于）', () => {
    it('距离恰好等于容差 4 px（间隔 200 ms）→ 不发双击', () => {
      const h = makeHarness();
      h.click(100, 100);
      now += 200;
      h.click(104, 100);
      expect(h.doubleClicks).toHaveLength(0);
      expect(h.clicks).toHaveLength(2);
    });

    it('间隔恰好等于 500 ms（同一点）→ 不发双击', () => {
      const h = makeHarness();
      h.click(100, 100);
      now += 500;
      h.click(100, 100);
      expect(h.doubleClicks).toHaveLength(0);
      expect(h.clicks).toHaveLength(2);
    });

    it('边界内侧：距离 3 px 且间隔 499 ms → 发 1 次双击', () => {
      const h = makeHarness();
      h.click(100, 100);
      now += 499;
      h.click(103, 100);
      expect(h.doubleClicks).toHaveLength(1);
      expect(h.clicks).toHaveLength(2);
    });
  });

  describe('⑤ LEFT_CLICK 既有判定不变（位移 < 4 px 且按压时长 < 500 ms）', () => {
    it('静止短按 → 1 次 LEFT_CLICK，载荷为抬起位置', () => {
      const h = makeHarness();
      h.click(50, 60, 100, 3); // 按压 100 ms、位移 3 px
      expect(h.clicks).toEqual([{ x: 53, y: 60 }]);
      expect(h.doubleClicks).toHaveLength(0);
    });

    it('边界内侧：位移 3 px 且按压 499 ms → 仍是 LEFT_CLICK', () => {
      const h = makeHarness();
      h.click(50, 60, 499, 3);
      expect(h.clicks).toHaveLength(1);
    });

    it('位移 ≥ 4 px（拖拽，含恰好 4 px）→ 只有 LEFT_UP，无 LEFT_CLICK', () => {
      const h = makeHarness();
      h.click(50, 60, 100, 4); // 边界：恰好 4 px
      h.click(150, 60, 100, 10); // 明显拖拽
      expect(h.clicks).toHaveLength(0);
      expect(h.doubleClicks).toHaveLength(0);
      expect(h.sequence).toEqual(['LEFT_DOWN', 'LEFT_UP', 'LEFT_DOWN', 'LEFT_UP']);
    });

    it('按压 ≥ 500 ms（长按，含恰好 500 ms）→ 只有 LEFT_UP，无 LEFT_CLICK', () => {
      const h = makeHarness();
      h.click(50, 60, 500); // 边界：恰好 500 ms
      h.click(50, 60, 800); // 明显长按
      expect(h.clicks).toHaveLength(0);
      expect(h.doubleClicks).toHaveLength(0);
      expect(h.sequence).toEqual(['LEFT_DOWN', 'LEFT_UP', 'LEFT_DOWN', 'LEFT_UP']);
    });
  });

  describe('触摸路径沿用同一规则（_onTouchEnd → _endLeftPress，不另写一套）', () => {
    it('同点两次轻触、间隔 200 ms → 1 次 LEFT_DOUBLE_CLICK', () => {
      const h = makeHarness();
      h.tap(200, 150);
      now += 200;
      h.tap(200, 150);
      expect(h.clicks).toHaveLength(2);
      expect(h.doubleClicks).toHaveLength(1);
      expect(h.doubleClicks[0]).toEqual({ x: 200, y: 150 });
    });

    it('相距 100 px、间隔 150 ms 的两次轻触 → 不发双击，两次 LEFT_CLICK 照发', () => {
      const h = makeHarness();
      h.tap(200, 150);
      now += 150;
      h.tap(300, 150);
      expect(h.clicks).toHaveLength(2);
      expect(h.doubleClicks).toHaveLength(0);
    });
  });

  it('首次点击不发双击（即使 performance.now() 距时间原点 < 500 ms）', () => {
    now = 100;
    const h = makeHarness();
    h.click(10, 10);
    expect(h.clicks).toHaveLength(1);
    expect(h.doubleClicks).toHaveLength(0);
  });
});
