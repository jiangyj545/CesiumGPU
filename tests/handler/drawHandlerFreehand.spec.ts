/**
 * drawHandlerFreehand.spec.ts – DrawHandler 的 `freehand`（自由手绘）模式（2026-12-06）。
 *
 * 交互：LEFT_DOWN 起笔（首顶点走精确拾取，异步）→ 按住左键 MOUSE_MOVE 逐个追加地面顶点
 * （离上一个顶点 ≥ 最小间距才追加；同步射线求交，无 GPU 回读）→ LEFT_UP 收笔成线
 * （`draw-freehand` 折线，≥ 2 个顶点；原地单击不成线、停留在模式里）。
 *
 * 最小间距 = max(2 m, 相机大地高 × 0.002)：1 km 高 → 2 m（细），100 km 高 → 200 m（粗）。
 *
 * 环境为 node（无 DOM）：照 tests/handler/drawHandlerRectangle.spec.ts 用最小 EventTarget 桩搭
 * canvas / window，鼠标事件走**真实** ScreenSpaceEventHandler → DrawHandler；相机用真 `Camera`
 * （1 km / 100 km 正俯视），`scene.pick` 桩返回 null → 首顶点与拖动顶点同走射线求交，口径一致。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DrawHandler } from '../../src/handler/DrawHandler';
import type { DrawEndEvent } from '../../src/handler/DrawHandler';
import type { Viewer } from '../../src/core/Viewer';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Measure } from '../../src/analysis/Measure';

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

  dispatch(type: string, event: object): void {
    for (const listener of this._byType.get(type) ?? []) listener(event as Event);
  }
}

const PX = 1000; // 画布 CSS 尺寸（宽 = 高 → fov 60° 作用于两边）

function mouseEvent(button: number, clientX: number, clientY: number): object {
  return { button, clientX, clientY, preventDefault: () => undefined };
}

/** 归一化 ECEF → [lonDeg, latDeg]（引擎 TRUE 椭球参数化反算，同 drawHandlerRectangle.spec）。 */
function lonLatDeg(p: Cartesian3): [number, number] {
  const e2 = 1.0 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;
  return [
    (Math.atan2(p.y, p.x) * 180) / Math.PI,
    (Math.atan2(p.z / (1.0 - e2), Math.hypot(p.x, p.y)) * 180) / Math.PI,
  ];
}

const tick = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

interface Harness {
  draw: DrawHandler;
  viewer: { drawMode: boolean };
  camera: Camera;
  entities: EntityCollection;
  ends: DrawEndEvent[];
  /** window 桩（mousemove / mouseup 监听在 window 上）。 */
  win: FakeTarget;
  /** canvas 桩（mousedown 监听在 canvas 上）。 */
  canvas: FakeTarget;
  /** canvas 按下 → window 抬起（同一点、同步 → 计为一次单击）。 */
  click: (x: number, y: number) => Promise<void>;
  down: (x: number, y: number) => void;
  move: (x: number, y: number) => void;
  up: (x: number, y: number) => Promise<void>;
  /** 右键单击（成线 / 结束）。 */
  rightClick: (x: number, y: number) => void;
}

/** 搭 DrawHandler：真 Camera 正俯视 (110°E, 30°N)，画布 1000×1000 CSS px。 */
function makeHarness(heightM: number, pick: () => Promise<unknown> = async () => null): Harness {
  const canvas = Object.assign(new FakeTarget(), {
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
    clientWidth: PX,
    clientHeight: PX,
  });
  const windowStub = new FakeTarget();
  vi.stubGlobal('window', windowStub); // mousemove / mouseup 监听在 window 上

  const camera = new Camera();
  camera.setView({
    destination: { lon: 110, lat: 30, height: heightM },
    orientation: { heading: 0, pitch: -Math.PI / 2, roll: 0 },
  });
  const entities = new EntityCollection();
  const viewer = {
    canvas,
    drawMode: false,
    camera,
    scene: { entities, pick },
    globe: { terrainLayer: null },
  };
  const draw = new DrawHandler(viewer as unknown as Viewer);
  const ends: DrawEndEvent[] = [];
  draw.drawEnd.addListener((e: DrawEndEvent) => { ends.push(e); });
  const down = (x: number, y: number): void => { canvas.dispatch('mousedown', mouseEvent(0, x, y)); };
  const move = (x: number, y: number): void => { windowStub.dispatch('mousemove', mouseEvent(0, x, y)); };
  const up = async (x: number, y: number): Promise<void> => {
    windowStub.dispatch('mouseup', mouseEvent(0, x, y));
    await tick();
  };
  const click = async (x: number, y: number): Promise<void> => {
    down(x, y);
    await up(x, y);
  };
  const rightClick = (x: number, y: number): void => {
    canvas.dispatch('mousedown', mouseEvent(2, x, y));
    windowStub.dispatch('mouseup', mouseEvent(2, x, y));
  };
  return { draw, viewer, camera, entities, ends, win: windowStub, canvas: canvas as FakeTarget, click, down, move, up, rightClick };
}

/** 正俯视机位下每像素对应的地面米数（fov 60° 作用于宽边 1000 px）。 */
function metresPerPixel(heightM: number): number {
  return (2 * Math.tan((60 * Math.PI) / 180 / 2) * heightM) / PX;
}

describe('DrawHandler freehand：按住左键拖动成线', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('① 1 km 正俯视：从屏心向东拖 200 px（20 步）→ 一条 draw-freehand 折线 21 个顶点，经度单调向东，松手处不重复加点', async () => {
    const h = makeHarness(1000);
    h.draw.start('freehand');
    expect(h.draw.activeType).toBe('freehand');
    expect(h.viewer.drawMode).toBe(true);

    h.down(500, 500);
    await tick(); // 首顶点（异步拾取回落到射线求交）
    for (let i = 1; i <= 20; i++) h.move(500 + i * 10, 500);
    await h.up(700, 500); // 松手处 = 最后一个顶点（间距 0）→ 不追加

    expect(h.ends).toHaveLength(1);
    const positions = h.ends[0].positions;
    expect(positions).toHaveLength(21);
    expect(h.ends[0].entity.name).toBe('draw-freehand');
    expect(h.ends[0].entity.polyline?.positions).toHaveLength(21);
    const ring = positions.map(lonLatDeg);
    // 起笔在屏心 (110°E, 30°N)
    expect(ring[0][0]).toBeCloseTo(110, 3);
    expect(ring[0][1]).toBeCloseTo(30, 4);
    // 经度单调向东、纬度基本不变（水平拖动）
    for (let i = 1; i < ring.length; i++) {
      expect(ring[i][0]).toBeGreaterThan(ring[i - 1][0]);
      expect(Math.abs(ring[i][1] - 30)).toBeLessThan(0.002);
    }
    // 总东西向跨度 ≈ 200 px × 每像素米数（正俯视平地近似，±10%）
    const spanM = Cartesian3.distance(positions[0], positions[positions.length - 1]) * Measure.EARTH_SCALE;
    expect(spanM).toBeGreaterThan(200 * metresPerPixel(1000) * 0.9);
    expect(spanM).toBeLessThan(200 * metresPerPixel(1000) * 1.1);
    // 相邻顶点间距都 ≥ 最小间距（1 km 高 → 2 m），且约等于 10 px
    for (let i = 1; i < positions.length; i++) {
      const d = Cartesian3.distance(positions[i], positions[i - 1]) * Measure.EARTH_SCALE;
      expect(d).toBeGreaterThanOrEqual(2);
    }
    // 预览实体已移除：集合里只有最终那条线；仍停留在绘制模式
    expect(h.entities.length).toBe(1);
    expect(h.draw.activeType).toBe('freehand');
    expect(h.viewer.drawMode).toBe(true);
    h.draw.destroy();
  });

  it('② 100 km 正俯视：最小间距升到 200 m——0.5 px（≈58 m）的小步移动每 4 步左右才出一个顶点', async () => {
    const h = makeHarness(100_000);
    h.draw.start('freehand');
    h.down(500, 500);
    await tick();
    for (let i = 1; i <= 20; i++) h.move(500 + i * 0.5, 500);
    await h.up(510, 500);

    expect(h.ends).toHaveLength(1);
    const positions = h.ends[0].positions;
    const minSegmentM = 100_000 * 0.002; // 200 m
    const spanM = Cartesian3.distance(positions[0], positions[positions.length - 1]) * Measure.EARTH_SCALE;
    // 10 px ≈ 1.15 km：按 200 m 间距应出 5 段左右（允许端点取整 ±1 段）
    const expectedSegments = spanM / minSegmentM;
    expect(expectedSegments).toBeGreaterThan(4);
    expect(expectedSegments).toBeLessThan(7);
    expect(positions.length).toBeGreaterThanOrEqual(Math.floor(expectedSegments));
    expect(positions.length).toBeLessThanOrEqual(Math.ceil(expectedSegments) + 1);
    for (let i = 1; i < positions.length; i++) {
      const d = Cartesian3.distance(positions[i], positions[i - 1]) * Measure.EARTH_SCALE;
      expect(d, `顶点 ${i} 离上一个顶点`).toBeGreaterThanOrEqual(minSegmentM - 0.5);
    }
    h.draw.destroy();
  });

  it('③ 原地单击（无拖动）：不成线、无实体、不触发 drawEnd，仍停留在模式里；随后正常拖动可成线', async () => {
    const h = makeHarness(1000);
    h.draw.start('freehand');
    await h.click(500, 500);
    expect(h.ends).toHaveLength(0);
    expect(h.entities.length).toBe(0);
    expect(h.draw.activeType).toBe('freehand');

    h.down(500, 500);
    await tick();
    h.move(520, 500);
    h.move(540, 500);
    await h.up(540, 500);
    expect(h.ends).toHaveLength(1);
    expect(h.ends[0].positions).toHaveLength(3);
    h.draw.destroy();
  });

  it('④ 拖动中 stop()：退出模式、不成线；之后的抬起 / 移动不再出点', async () => {
    const h = makeHarness(1000);
    h.draw.start('freehand');
    h.down(500, 500);
    await tick();
    h.move(520, 500);
    h.draw.stop();
    expect(h.viewer.drawMode).toBe(false);
    expect(h.draw.activeType).toBeNull();
    h.move(540, 500);
    await h.up(540, 500);
    expect(h.ends).toHaveLength(0);
    expect(h.entities.length).toBe(0);
    h.draw.destroy();
  });

  it('⑤ 起笔拾取还没落定就松手：迟到的拾取结果被丢弃（不凭空冒出一条线）', async () => {
    let resolvePick: (v: unknown) => void = () => undefined;
    const pendingPick = (): Promise<unknown> => new Promise((resolve) => { resolvePick = resolve; });
    const h = makeHarness(1000, pendingPick);
    h.draw.start('freehand');
    h.down(500, 500);
    await h.up(500, 500); // 拾取仍挂着：顶点 0 个 → 取消草稿
    expect(h.ends).toHaveLength(0);
    resolvePick(null); // 迟到的拾取结果
    await tick();
    await tick();
    h.move(520, 500);
    expect(h.entities.length).toBe(0);
    expect(h.ends).toHaveLength(0);
    h.draw.destroy();
  });

  it('⑥ 拖动中右键：收笔成线（其后仍按着左键移动不再出点）', async () => {
    const h = makeHarness(1000);
    h.draw.start('freehand');
    h.down(500, 500);
    await tick();
    h.move(520, 500);
    h.rightClick(520, 500);
    expect(h.ends).toHaveLength(1);
    expect(h.ends[0].positions).toHaveLength(2);
    h.move(540, 500);
    await h.up(540, 500);
    expect(h.ends).toHaveLength(1);
    expect(h.entities.length).toBe(1);
    h.draw.destroy();
  });

  it('⑦ 回归：polyline / polygon 的「左键取点、右键结束」流程不受新增的 LEFT_DOWN / LEFT_UP 动作影响', async () => {
    const h = makeHarness(1000);
    h.draw.start('polyline');
    await h.click(500, 500);
    await h.click(520, 500);
    expect(h.ends).toHaveLength(0); // 折线要点右键才结束
    h.rightClick(520, 500);
    expect(h.ends).toHaveLength(1);
    expect(h.ends[0].entity.name).toBe('draw-polyline');
    expect(h.ends[0].positions).toHaveLength(2);

    h.draw.start('polygon');
    await h.click(500, 500);
    await h.click(520, 500);
    await h.click(510, 520);
    h.rightClick(510, 520);
    expect(h.ends).toHaveLength(2);
    expect(h.ends[1].entity.name).toBe('draw-polygon');
    expect(h.ends[1].positions).toHaveLength(3);
    // 拖动（按下 → 移动 1 px → 抬起）在 polyline 模式下只算一次单击：一个顶点，不成线、不出预览残留
    h.draw.start('polyline');
    h.down(500, 500);
    h.move(501, 500); // 1 px < 4 px → 仍计为单击
    await h.up(501, 500);
    expect(h.ends).toHaveLength(2);
    h.draw.stop();
    expect(h.entities.values.every((e) => e.name !== 'draw-preview')).toBe(true);
    h.draw.destroy();
  });
});
