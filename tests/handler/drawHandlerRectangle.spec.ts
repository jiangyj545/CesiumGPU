/**
 * drawHandlerRectangle.spec.ts – DrawHandler 矩形跨 ±180° 经线走短边回归。
 *
 * 背景（2026-11-24）：`_rectanglePositions` 取两角的 min/max 经度当西/东边界。两角
 * 分居 ±180° 两侧时（179°E 与 179°W），`Cartographic.fromCartesian` 的 atan2 把经度
 * 归到 (−180°, 180°]，min/max 区间成了 358°——矩形按「绕大半圈」的区间取角，顶点序
 * 也跟着变成球面上的顺时针（文档约定「自西南角起逆时针」被破坏）。修复后区间
 * > 180° 即判为跨经线：以靠近 +180° 的角为西边界，东边界解绕过 180°（179° → 181°）。
 *
 * 环境为 node（vitest.config.ts，无 DOM）：照 tests/core/screenSpaceEventHandlerDoubleClick.spec.ts
 * 用最小 EventTarget 桩搭 canvas / window，鼠标事件走真实 ScreenSpaceEventHandler →
 * DrawHandler 点击链路；scene.pick 桩把画布坐标 (x, y) 直接映射为经纬度拾取结果。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DrawHandler } from '../../src/handler/DrawHandler';
import type { DrawEndEvent } from '../../src/handler/DrawHandler';
import type { Viewer } from '../../src/core/Viewer';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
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

  /** 向该类型的全部监听器派发一个事件（按注册顺序，同步）。 */
  dispatch(type: string, event: object): void {
    for (const listener of this._byType.get(type) ?? []) listener(event as Event);
  }
}

/** MouseEvent 最小形状（handler 只读 button / clientX / clientY）。 */
function mouseEvent(button: number, clientX: number, clientY: number): object {
  return { button, clientX, clientY, preventDefault: () => undefined };
}

/** 拾取结果（归一化 ECEF）：经纬度（度）处的椭球面点。 */
function pickAt(lonDeg: number, latDeg: number): Cartesian3 {
  return Cartesian3.fromDegreesNormalized(lonDeg, latDeg);
}

/**
 * 矩形角点（归一化 ECEF = 椭球面点单位化后的方向）→ [lonDeg, latDeg]。
 * 按引擎 TRUE 椭球参数化反算（tanφ = z / ((1−e²)·hypot(x, y))，同
 * `Measure.clampToTerrain`）：对径向缩放过的点精确成立；经度落在 (−180°, 180°]。
 */
function lonLatDeg(p: Cartesian3): [number, number] {
  const e2 = 1.0 - Measure.POLAR_RATIO * Measure.POLAR_RATIO;
  return [
    (Math.atan2(p.y, p.x) * 180) / Math.PI,
    (Math.atan2(p.z / (1.0 - e2), Math.hypot(p.x, p.y)) * 180) / Math.PI,
  ];
}

/** a → b 的经度差，归一到 (−180°, 180°]：正值 = 向东。 */
function deltaLonEast(a: [number, number], b: [number, number]): number {
  const d = b[0] - a[0];
  return d > 180 ? d - 360 : d <= -180 ? d + 360 : d;
}

/** 搭 DrawHandler：canvas 桩（rect 原点 0,0 → canvas 坐标 = client 坐标）+ window 桩。 */
function makeHarness() {
  const canvas = Object.assign(new FakeTarget(), {
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
  });
  const windowStub = new FakeTarget();
  vi.stubGlobal('window', windowStub); // mousemove / mouseup 监听在 window 上

  const entities = new EntityCollection();
  const viewer = {
    canvas,
    drawMode: false,
    scene: {
      entities,
      // 拾取桩：画布坐标 (x, y) 即经纬度（度）——点击 (179, 12) = 拾取 179°E / 12°N
      pick: async (x: number, y: number) => ({ worldPosition: pickAt(x, y) }),
    },
    globe: { terrainLayer: null }, // 无地形层：角点保持椭球面
  };
  const draw = new DrawHandler(viewer as unknown as Viewer);
  const ends: DrawEndEvent[] = [];
  draw.drawEnd.addListener((e: DrawEndEvent) => {
    ends.push(e);
  });

  /** 鼠标单击（canvas 按下 → window 抬起），并等异步拾取落定。 */
  const click = async (x: number, y: number): Promise<void> => {
    canvas.dispatch('mousedown', mouseEvent(0, x, y));
    windowStub.dispatch('mouseup', mouseEvent(0, x, y));
    await new Promise((resolve) => setTimeout(resolve, 0));
  };
  return { draw, viewer, entities, ends, click };
}

/** 期望环（[[lon, lat], …]，度）与实际环逐分量近似相等。 */
function expectRing(actual: Array<[number, number]>, expected: Array<[number, number]>): void {
  expect(actual).toHaveLength(expected.length);
  actual.forEach(([lon, lat], i) => {
    expect(lon).toBeCloseTo(expected[i][0], 6);
    expect(lat).toBeCloseTo(expected[i][1], 6);
  });
}

/** 跨经线矩形的期望环：西南角（179°E）起逆时针，东边界解绕为 181°（≡ −179°）。 */
const STRADDLING: Array<[number, number]> = [[179, 10], [-179, 10], [-179, 12], [179, 12]];

describe('DrawHandler 矩形：跨 ±180° 经线走短边', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('① 两角 179°E/12°N 与 179°W/10°N：西南角起逆时针，南边沿向东 2°（而非向西 358°）', async () => {
    const h = makeHarness();
    h.draw.start('rectangle');
    await h.click(179, 12);
    await h.click(-179, 10);

    expect(h.ends).toHaveLength(1);
    const ring = h.ends[0].positions.map(lonLatDeg);
    expectRing(ring, STRADDLING);
    // 南边沿（环 0→1）向东 2° = 跨经线走短边；旧实现为 [(−179,10),(179,10),…] 即向西 2°
    expect(deltaLonEast(ring[0], ring[1])).toBeCloseTo(2, 6);
    // 入库实体恰一个 draw-polygon，轮廓即同一组 4 角
    expect(h.entities.length).toBe(1);
    expect(h.entities.values[0].name).toBe('draw-polygon');
    expect(h.ends[0].entity.polygon?.hierarchy?.positions).toHaveLength(4);
    h.draw.destroy();
  });

  it('② 跨经线与点击先后无关：先点 179°W 再点 179°E 得到同一个矩形', async () => {
    const h = makeHarness();
    h.draw.start('rectangle');
    await h.click(-179, 12);
    await h.click(179, 10);

    expect(h.ends).toHaveLength(1);
    expectRing(h.ends[0].positions.map(lonLatDeg), STRADDLING);
    h.draw.destroy();
  });

  it('③ 不跨经线：顶点序不变（回归）——西南角起逆时针，与点击先后无关', async () => {
    const h = makeHarness();
    h.draw.start('rectangle');
    await h.click(110, 30);
    await h.click(112, 32);
    expect(h.ends).toHaveLength(1);
    expectRing(h.ends[0].positions.map(lonLatDeg), [[110, 30], [112, 30], [112, 32], [110, 32]]);

    // 完成一个形状后停留在绘制模式；反序点对角（东南 → 西北）仍是同一矩形
    await h.click(113, 33);
    await h.click(111, 31);
    expect(h.ends).toHaveLength(2);
    expectRing(h.ends[1].positions.map(lonLatDeg), [[111, 31], [113, 31], [113, 33], [111, 33]]);
    h.draw.destroy();
  });

  it('④ stop() 取消草稿：退出绘制模式、无实体入库，其后的点击不再触发 drawEnd', async () => {
    const h = makeHarness();
    h.draw.start('rectangle');
    expect(h.draw.activeType).toBe('rectangle');
    expect(h.viewer.drawMode).toBe(true);
    await h.click(179, 12); // 已点第一个角（草稿进行中）

    h.draw.stop(); // 92 页：绘制中再点一次按钮 / 按 Esc → draw.stop()
    expect(h.draw.activeType).toBeNull();
    expect(h.viewer.drawMode).toBe(false);

    await h.click(-179, 10); // 草稿已丢弃：这一下不该补成矩形
    expect(h.ends).toHaveLength(0);
    expect(h.entities.length).toBe(0);
    h.draw.destroy();
  });
});
