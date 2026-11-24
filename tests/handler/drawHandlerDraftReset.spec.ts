/**
 * drawHandlerDraftReset.spec.ts – DrawHandler 草稿被重置后，迟到的拾取结果不再
 * 残留为顶点（2026-11-24）。
 *
 * 背景：`_onLeftClick` 是异步的——`await _pickSurface()` 返回之后才把拾取点 push
 * 进草稿。双击的第二下同时触发 LEFT_CLICK 与 LEFT_DOUBLE_CLICK：LEFT_CLICK 发起
 * 拾取（此刻还没返回），LEFT_DOUBLE_CLICK 同步 `_finish()` 完成折线并
 * `_resetDraft()` 清空草稿；随后那次拾取返回，模式没变，于是这个点被 push 进
 * **新草稿**——用户只动一下鼠标就冒出带 1 个残留顶点的橡皮筋预览，下一条线也
 * 从那里起头。修复：`_resetDraft()` 自增草稿代数 `_draftEpoch`，点击在 await 前
 * 记下代数，返回后不一致即丢弃。
 *
 * 搭桩同 drawHandlerRectangle.spec.ts（最小 EventTarget + 真实
 * ScreenSpaceEventHandler + scene.pick 桩，画布坐标即经纬度），另加两件：
 *  - 可控时钟（performance.now）：决定两次点击是否配成双击（间隔 < 500 ms 且
 *    相距 < 4 px）；
 *  - 拾取闸门：scene.pick 返回的 Promise 由用例逐个放行，用来确定性地构造
 *    「拾取还没返回时草稿已被重置」的竞态。
 *
 * 矩形两次取角、stop() 之后的点击不再触发 drawEnd：见 drawHandlerRectangle.spec.ts
 * （走的是同一条 `_onLeftClick` / `_resetDraft` 链路）。
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DrawHandler } from '../../src/handler/DrawHandler';
import type { DrawEndEvent, DrawType } from '../../src/handler/DrawHandler';
import type { Viewer } from '../../src/core/Viewer';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Cartesian3 } from '../../src/math/Cartesian3';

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

/** 拾取结果（归一化 ECEF）：画布坐标 (x, y) 即经纬度（度）处的椭球面点。 */
function pickAt(lonDeg: number, latDeg: number): Cartesian3 {
  return Cartesian3.fromDegreesNormalized(lonDeg, latDeg);
}

/** 等异步拾取的后续（微任务）跑完。 */
function settle(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** 当前预览实体（name = 'draw-preview'）的折线顶点；没有预览 → null。 */
function previewPolyline(entities: EntityCollection): Cartesian3[] | null {
  const preview = entities.values.find((e) => e.name === 'draw-preview');
  if (preview === undefined || preview.polyline === undefined) return null;
  const positions = preview.polyline.positions;
  return Array.isArray(positions) ? positions : null;
}

/** 搭 DrawHandler：canvas 桩（rect 原点 0,0 → canvas 坐标 = client 坐标）+ window 桩 + 拾取闸门。 */
function makeHarness() {
  const canvas = Object.assign(new FakeTarget(), {
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
    clientWidth: 800,
    clientHeight: 600,
  });
  const windowStub = new FakeTarget();
  vi.stubGlobal('window', windowStub); // mousemove / mouseup 监听在 window 上

  // 拾取闸门：每次 scene.pick 的 Promise 挂起，直到用例 release()。
  const pending: Array<() => void> = [];
  const gate = {
    pendingCount: (): number => pending.length,
    /** 按点击顺序放行全部悬而未决的拾取，并等 handler 里的后续跑完。 */
    release: async (): Promise<void> => {
      while (pending.length > 0) pending.shift()!();
      await settle();
    },
  };

  const entities = new EntityCollection();
  // 相机桩：正上方俯视北极（位置 (0,0,2)、朝 −z），画布 800×600、fov 90°。
  // 只为 mousemove 的射线求交（_rayGlobe）服务：画布中心 (400, 300) 的光线必中球面。
  const camera = {
    position: new Cartesian3(0, 0, 2),
    direction: new Cartesian3(0, 0, -1),
    right: new Cartesian3(1, 0, 0),
    up: new Cartesian3(0, 1, 0),
    frustum: { fov: Math.PI / 2, aspectRatio: 800 / 600 },
  };
  const viewer = {
    canvas,
    drawMode: false,
    camera,
    scene: {
      entities,
      pick: (x: number, y: number): Promise<{ worldPosition: Cartesian3 }> =>
        new Promise((resolve) => {
          pending.push(() => resolve({ worldPosition: pickAt(x, y) }));
        }),
    },
    globe: { terrainLayer: null }, // 无地形层
  };
  const draw = new DrawHandler(viewer as unknown as Viewer);
  const ends: DrawEndEvent[] = [];
  draw.drawEnd.addListener((e: DrawEndEvent) => {
    ends.push(e);
  });

  /** 鼠标左键单击（canvas 按下 → window 抬起），不等待拾取。 */
  const clickNow = (x: number, y: number): void => {
    canvas.dispatch('mousedown', mouseEvent(0, x, y));
    windowStub.dispatch('mouseup', mouseEvent(0, x, y));
  };
  /** 左键单击并等它的拾取落定（= 拾取立即返回的常规情形）。 */
  const click = async (x: number, y: number): Promise<void> => {
    clickNow(x, y);
    await gate.release();
  };
  /** 鼠标右键单击（RIGHT_CLICK = 结束折线 / 多边形）。 */
  const rightClick = (x: number, y: number): void => {
    canvas.dispatch('mousedown', mouseEvent(2, x, y));
    windowStub.dispatch('mouseup', mouseEvent(2, x, y));
  };
  /** 鼠标移动到画布坐标 (x, y)。 */
  const move = (x: number, y: number): void => {
    windowStub.dispatch('mousemove', mouseEvent(0, x, y));
  };
  return { draw, viewer, entities, ends, gate, click, clickNow, rightClick, move };
}

/** 画布中心：相机桩的天底点，射线必中球面。 */
const CENTER: [number, number] = [400, 300];
/** 几个拾取点（画布坐标 = 经纬度度数）。 */
const A: [number, number] = [110, 30];
const B: [number, number] = [112, 32];
const C: [number, number] = [111, 31];
const D: [number, number] = [110, 32];

describe('DrawHandler：草稿被重置后迟到的拾取结果不再残留为顶点', () => {
  beforeEach(() => {
    now = 1000;
    vi.spyOn(performance, 'now').mockImplementation(() => now);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('① 画线：点 A → 在 B 处同点双击结束，再 mousemove 不出现带残留顶点的预览', async () => {
    const h = makeHarness();
    h.draw.start('polyline');
    await h.click(A[0], A[1]);
    now += 600; // 离 A 足够久：B 处的两下不会与 A 配成双击
    await h.click(B[0], B[1]); // 双击第一下：B 入草稿
    now += 150;
    h.clickNow(B[0], B[1]); // 第二下：LEFT_CLICK（拾取未返回）→ LEFT_DOUBLE_CLICK → _finish()

    // 双击的同步阶段：A→B 的折线已完成入库，第二下的拾取还悬着
    expect(h.ends).toHaveLength(1);
    expect(h.ends[0].positions).toHaveLength(2);
    expect(h.ends[0].entity.name).toBe('draw-polyline');
    expect(h.gate.pendingCount()).toBe(1);
    await h.gate.release(); // 第二下的拾取此刻才返回：必须被丢弃
    expect(h.entities.length).toBe(1);

    h.move(CENTER[0], CENTER[1]);
    expect(previewPolyline(h.entities), '双击后动一下鼠标不应冒出预览').toBeNull();
    expect(h.entities.length).toBe(1);

    // 下一条线从干净草稿起头：单点 C 后预览 = [C, 光标]，而不是 [B, C, 光标]
    now += 600;
    await h.click(C[0], C[1]);
    h.move(CENTER[0], CENTER[1]);
    const preview = previewPolyline(h.entities);
    expect(preview, '新草稿的预览顶点').toHaveLength(2);
    expect(Cartesian3.distance(preview![0], pickAt(C[0], C[1]))).toBeLessThan(1e-12);
    expect(Cartesian3.distance(preview![1], pickAt(C[0], C[1]))).toBeGreaterThan(1e-3);
    h.draw.destroy();
  });

  it('② 正常连点（间隔 > 500 ms）两个点后草稿仍有 2 个顶点', async () => {
    const h = makeHarness();
    h.draw.start('polyline');
    await h.click(A[0], A[1]);
    now += 800;
    await h.click(B[0], B[1]);

    // 两下都是普通单击：既没结束，也没提前生成实体
    expect(h.ends).toHaveLength(0);
    expect(h.entities.length).toBe(0);
    h.move(CENTER[0], CENTER[1]);
    const preview = previewPolyline(h.entities);
    expect(preview, '预览 = [A, B, 光标]').toHaveLength(3);
    expect(Cartesian3.distance(preview![0], pickAt(A[0], A[1]))).toBeLessThan(1e-12);
    expect(Cartesian3.distance(preview![1], pickAt(B[0], B[1]))).toBeLessThan(1e-12);

    // 右键结束 → 恰好 2 个顶点的折线
    h.rightClick(CENTER[0], CENTER[1]);
    expect(h.ends).toHaveLength(1);
    expect(h.ends[0].positions).toHaveLength(2);
    expect(previewPolyline(h.entities)).toBeNull();
    h.draw.destroy();
  });

  it('③ 拾取较慢：双击的两下拾取都未返回时 _finish() 因顶点不足取消草稿，之后两份拾取都被丢弃', async () => {
    const h = makeHarness();
    h.draw.start('polyline');
    await h.click(A[0], A[1]);
    now += 600;
    h.clickNow(B[0], B[1]); // 第一下：拾取悬而未决
    now += 150;
    h.clickNow(B[0], B[1]); // 第二下：LEFT_CLICK + LEFT_DOUBLE_CLICK
    expect(h.gate.pendingCount()).toBe(2);

    // 此刻草稿只有 A（顶点不足）→ 取消草稿、不发 drawEnd
    expect(h.ends).toHaveLength(0);
    await h.gate.release();
    h.move(CENTER[0], CENTER[1]);
    expect(previewPolyline(h.entities), '取消后的两份迟到拾取都应丢弃').toBeNull();
    expect(h.entities.length).toBe(0);
    h.draw.destroy();
  });

  it.each([
    ['polyline', '同模式重启'],
    ['polygon', '切换到多边形'],
  ] as Array<[DrawType, string]>)(
    '④ 拾取未返回时重启为 %s（%s）：迟到的拾取不落进新会话的草稿',
    async (nextType, _label) => {
      const h = makeHarness();
      h.draw.start('polyline');
      h.clickNow(A[0], A[1]); // 拾取悬而未决
      h.draw.stop();
      h.draw.start(nextType);
      expect(h.draw.activeType).toBe(nextType);

      await h.gate.release();
      h.move(CENTER[0], CENTER[1]);
      expect(previewPolyline(h.entities), '新会话的草稿应为空').toBeNull();
      expect(h.ends).toHaveLength(0);
      h.draw.destroy();
    },
  );

  it('⑤ 画面：正常取四个点后同点双击结束，得到 4 顶点多边形且无残留预览', async () => {
    const h = makeHarness();
    h.draw.start('polygon');
    await h.click(A[0], A[1]);
    now += 600;
    await h.click(B[0], B[1]);
    now += 600;
    await h.click(C[0], C[1]);
    h.move(CENTER[0], CENTER[1]);
    // 3 个已取点 + 光标，轮廓再闭合回起点
    expect(previewPolyline(h.entities), '三点时的闭合预览').toHaveLength(5);

    now += 600;
    await h.click(D[0], D[1]); // 第 4 个顶点
    now += 150;
    h.clickNow(D[0], D[1]); // 双击第二下 → _finish()
    expect(h.ends).toHaveLength(1);
    expect(h.ends[0].positions).toHaveLength(4);
    expect(h.ends[0].entity.name).toBe('draw-polygon');
    expect(h.ends[0].entity.polygon?.hierarchy?.positions).toHaveLength(4);

    await h.gate.release();
    h.move(CENTER[0], CENTER[1]);
    expect(previewPolyline(h.entities)).toBeNull();
    expect(h.entities.length).toBe(1);
    h.draw.destroy();
  });

  it('⑥ 点模式：单击即完成（1 个顶点的 drawEnd + 1 个 draw-point），连续两次互不影响', async () => {
    const h = makeHarness();
    h.draw.start('point');
    await h.click(A[0], A[1]);
    expect(h.ends).toHaveLength(1);
    expect(h.ends[0].positions).toHaveLength(1);
    expect(h.entities.length).toBe(1);
    expect(h.entities.values[0].name).toBe('draw-point');

    now += 600;
    await h.click(B[0], B[1]);
    expect(h.ends).toHaveLength(2);
    expect(h.entities.length).toBe(2);
    h.move(CENTER[0], CENTER[1]);
    expect(previewPolyline(h.entities)).toBeNull();
    h.draw.destroy();
  });
});
