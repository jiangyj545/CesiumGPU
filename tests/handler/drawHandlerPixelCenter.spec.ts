/**
 * drawHandlerPixelCenter.spec.ts – DrawHandler 射线回退分支用「像素中心」口径（2026-11-27）。
 *
 * 背景：鼠标画线取地面点有两条路——GPU 拾取（`scene.pick`）和射线回退（`_rayGlobe`：
 * 按鼠标位置发一条射线与椭球求交）。GPU 那条路 `PickPass.pick` 按 `Math.round` 把落点
 * 归到所在纹素（= 像素），读的是纹素**中心**；回退分支却把鼠标坐标直接当连续坐标换算
 * NDC（视作像素左上角）。整数坐标 x：GPU 读的是 x + 0.5 处，回退用的是 x —— 两条路
 * 差半像素：近景（7 m 机位）约 0.4 cm，1500 km 机位就是公里级。
 *
 * 修复：`_rayGlobe` 先把 pos 换成所在像素的中心（`Math.round(pos.x) + 0.5`），再换算
 * NDC——与 `PickPass.pick` 的 `Math.round` 选纹素同语义。
 *
 * 覆盖（画布均为 W = H = 1000，每轴半像素 = 0.001 NDC）：
 *  T1 三个采样点：(500, 500) 画布中心——旧口径 NDC 恰为 (0, 0)（= 天底方向），新口径
 *     (0.001, −0.001)；(500, 400)——旧口径 (0, 0.2)，新口径 (0.001, 0.199)；(0, 0)——
 *     左上角像素，旧口径 (−1, 1)，新口径 (−0.999, 0.999)。每点：回退分支发出的
 *     direction 等于按像素中心独立算出的方向（各分量 12 位），且与旧口径的方向相差
 *     √2·0.001·tan(fov/2)（手算 fov 60°：1.414214 × 0.001 × 0.577350 = 8.165e-4，
 *     right ⊥ up 且均为单位向量 → 与相机朝向无关）；
 *  T2 小数坐标 (123.4, 567.6) 与 (123, 568) 落在同一纹素 → 同一条射线；且不等于
 *     「拿小数坐标直接换算」的方向；x.5 的进位方向与 Math.round 一致；
 *  T3 量级：1500 km 机位下新旧口径两条射线的落地点相距约 1.2 km（手算：0.001·tan30°
 *     × 1500 km = 0.866 km/轴，两轴合成 √2 × 0.866 = 1.225 km）。
 *
 * 搭桩同 drawHandlerShellLift.spec.ts（最小 EventTarget + 真 ScreenSpaceEventHandler +
 * scene.pick 桩返回 null → 走回退分支）；相机用真 Camera（`setView` 只给 destination =
 * 正俯视）。direction 用 `vi.spyOn(Measure, 'rayEllipsoid')` 透传截获。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DrawHandler } from '../../src/handler/DrawHandler';
import type { Viewer } from '../../src/core/Viewer';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Measure } from '../../src/analysis/Measure';

const EARTH = Measure.EARTH_SCALE;
/** 画布尺寸（CSS 像素）：正方形 → 每轴半像素 = 0.5 / 1000 × 2 = 0.001 NDC。 */
const W = 1000;
const H = 1000;

/** 最小 EventTarget 桩：按类型记录监听器。 */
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
}

/** 在 (lon, lat) 上空 height 米正俯视的真相机（setView 只给 destination → 朝地心）。 */
function nadirCamera(heightM: number): Camera {
  const camera = new Camera();
  camera.setView({ destination: { lon: 114.3, lat: 30.6, height: heightM } });
  camera.setAspectRatio(W / H);
  return camera;
}

/** 搭 DrawHandler：画布桩 clientWidth / clientHeight 即 CSS 像素尺寸；scene.pick 恒未命中。 */
function makeHarness(camera: Camera): DrawHandler {
  const canvas = Object.assign(new FakeTarget(), {
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
    clientWidth: W,
    clientHeight: H,
  });
  vi.stubGlobal('window', new FakeTarget()); // ScreenSpaceEventHandler 把 mousemove / mouseup 挂在 window 上
  const viewer = {
    canvas,
    camera,
    drawMode: false,
    scene: {
      entities: new EntityCollection(),
      pick: async () => null,
    },
    globe: { terrainLayer: null },
  };
  return new DrawHandler(viewer as unknown as Viewer);
}

/** 直接调私有 `_pickSurface`（两条拾取路径的汇合点；先例 drawHandlerShellLift.spec.ts）。 */
function pickSurface(draw: DrawHandler, x: number, y: number): Promise<Cartesian3 | null> {
  return (draw as unknown as {
    _pickSurface(pos: { x: number; y: number }): Promise<Cartesian3 | null>;
  })._pickSurface({ x, y });
}

/** 透传间谍：真实求交照常执行，只截获 (origin, direction)。 */
function spyRay() {
  return vi.spyOn(Measure, 'rayEllipsoid');
}

/** 取回退分支发给 Measure.rayEllipsoid 的 (origin, direction)：必须恰好调用一次。 */
function capturedRay(spy: ReturnType<typeof spyRay>): { origin: Cartesian3; direction: Cartesian3 } {
  expect(spy).toHaveBeenCalledTimes(1);
  const [origin, direction] = spy.mock.calls[0] as [Cartesian3, Cartesian3];
  return { origin, direction };
}

// ── 期望值的独立算式（「像素中心」定义本身 + 透视相机的视线方向定义） ───────────

/** 像素中心口径（新）：与 PickPass.pick 的 Math.round 选纹素同语义。 */
function ndcPixelCenter(x: number, y: number): [number, number] {
  return [
    ((Math.round(x) + 0.5) / W) * 2 - 1,
    1 - ((Math.round(y) + 0.5) / H) * 2,
  ];
}

/** 旧口径：鼠标坐标直接当连续坐标（= 像素左上角）。 */
function ndcLegacy(x: number, y: number): [number, number] {
  return [(x / W) * 2 - 1, 1 - (y / H) * 2];
}

/** 视线方向 = 中心方向 + ndcX·tan(半水平 fov)·right + ndcY·tan(半竖直 fov)·up（未归一化）。 */
function directionOf(camera: Camera, ndc: [number, number]): Cartesian3 {
  // Cesium fov 规则（2026-12-03）：frustum.fov 作用于宽高较大边——aspect ≥ 1 时是横向角，
  // 纵向 = tan(fov/2)/aspect；本 spec W = H → 两者相等，数值与旧口径相同
  const tanHalf = Math.tan(camera.frustum.fov * 0.5);
  const tanHalfFovY = camera.frustum.aspectRatio >= 1 ? tanHalf / camera.frustum.aspectRatio : tanHalf;
  const tanHalfFovX = tanHalfFovY * camera.frustum.aspectRatio;
  return new Cartesian3(
    camera.direction.x + ndc[0] * tanHalfFovX * camera.right.x + ndc[1] * tanHalfFovY * camera.up.x,
    camera.direction.y + ndc[0] * tanHalfFovX * camera.right.y + ndc[1] * tanHalfFovY * camera.up.y,
    camera.direction.z + ndc[0] * tanHalfFovX * camera.right.z + ndc[1] * tanHalfFovY * camera.up.z,
  );
}

/** 画布中心：旧口径在这点恰为 NDC (0, 0)（天底方向）。 */
const CENTER: [number, number] = [500, 500];

describe('DrawHandler 回退分支（_rayGlobe）：像素中心口径', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it.each([
    [500, 500],
    [500, 400],
    [0, 0],
  ])('T1 点 (%i, %i)：direction = 像素中心口径（12 位），与旧口径方向相差 √2·0.001·tan(fov/2)', async (x, y) => {
    const camera = nadirCamera(50_000);
    const draw = makeHarness(camera);
    const spy = spyRay();

    const picked = await pickSurface(draw, x, y);
    const { origin, direction } = capturedRay(spy);

    // 回退分支确实走到了求交，并给出椭球面上的点（无地形 → 贴 h = 0；半径 0.9966~1）。
    expect(picked).not.toBeNull();
    expect(Math.abs(Cartesian3.magnitude(picked!) - 1)).toBeLessThan(0.01);
    expect(origin).toBe(camera.position);

    // 发出的方向 = 像素中心口径的独立算式（各分量 12 位）。
    const expected = directionOf(camera, ndcPixelCenter(x, y));
    expect(direction.x).toBeCloseTo(expected.x, 12);
    expect(direction.y).toBeCloseTo(expected.y, 12);
    expect(direction.z).toBeCloseTo(expected.z, 12);

    // 且不等于旧口径：两者之差 = |0.001·t·right − 0.001·t·up| = √2·0.001·tan(fov/2)
    // （W = H → 两轴的 NDC 偏移都是 0.001；right ⊥ up、均为单位向量）。
    const legacy = directionOf(camera, ndcLegacy(x, y));
    const gap = Cartesian3.distance(direction, legacy);
    expect(gap).toBeGreaterThan(1e-4);
    expect(gap).toBeCloseTo(Math.sqrt(2) * 0.001 * Math.tan(camera.frustum.fov / 2), 6);
    draw.destroy();
  });

  it('T1b 画布中心 (500, 500)：旧口径 NDC 恰为 (0, 0)，新口径为 (0.001, −0.001)；旧方向就是天底方向', async () => {
    const camera = nadirCamera(50_000);
    const draw = makeHarness(camera);
    const spy = spyRay();

    await pickSurface(draw, CENTER[0], CENTER[1]);
    const { direction } = capturedRay(spy);

    expect(ndcLegacy(CENTER[0], CENTER[1])).toEqual([0, 0]);
    const [ndcX, ndcY] = ndcPixelCenter(CENTER[0], CENTER[1]);
    expect(ndcX).toBeCloseTo(0.001, 12);
    expect(ndcY).toBeCloseTo(-0.001, 12);
    // 手算 (500, 400)：旧口径 (0, 0.2)、新口径 (0.001, 0.199)——同是半像素偏移。
    expect(ndcLegacy(500, 400)[0]).toBeCloseTo(0, 12);
    expect(ndcLegacy(500, 400)[1]).toBeCloseTo(0.2, 12);
    expect(ndcPixelCenter(500, 400)[0]).toBeCloseTo(0.001, 12);
    expect(ndcPixelCenter(500, 400)[1]).toBeCloseTo(0.199, 12);

    const legacy = directionOf(camera, ndcLegacy(CENTER[0], CENTER[1]));
    expect(Cartesian3.distance(legacy, camera.direction)).toBe(0);
    expect(Cartesian3.distance(direction, camera.direction)).toBeGreaterThan(1e-4);
    draw.destroy();
  });

  it('T2 小数坐标 (123.4, 567.6) 与 (123, 568) 同纹素 → 同一条射线；不等于拿小数坐标直接换算的方向；x.5 进位同 Math.round', async () => {
    const camera = nadirCamera(50_000);
    const draw = makeHarness(camera);
    const spy = spyRay();

    await pickSurface(draw, 123.4, 567.6);
    const fractional = capturedRay(spy).direction;
    spy.mockClear();
    await pickSurface(draw, 123, 568);
    const integral = capturedRay(spy).direction;

    // 同一个纹素（Math.round(123.4) = 123、Math.round(567.6) = 568）→ 逐分量一致，
    // 且等于手算 NDC (−0.753, −0.137) 的方向。
    expect(fractional.x).toBeCloseTo(integral.x, 12);
    expect(fractional.y).toBeCloseTo(integral.y, 12);
    expect(fractional.z).toBeCloseTo(integral.z, 12);
    expect(integral.x).toBeCloseTo(directionOf(camera, [-0.753, -0.137]).x, 12);
    expect(integral.y).toBeCloseTo(directionOf(camera, [-0.753, -0.137]).y, 12);

    // 旧口径会拿 123.4 / 567.6 直接换算（NDC (−0.7532, −0.1352)）→ 明显是另一条射线
    // （手算方向差 ≈ 0.577 × √(0.0002² + 0.0018²) ≈ 1.0e-3）。
    const legacy = directionOf(camera, ndcLegacy(123.4, 567.6));
    expect(Cartesian3.distance(fractional, legacy)).toBeGreaterThan(1e-4);

    // x.5 向上进位（Math.round 语义，与 PickPass.pick 选纹素一致）：(123.5, 568.5) 属于纹素 (124, 569)。
    spy.mockClear();
    await pickSurface(draw, 123.5, 568.5);
    const tie = capturedRay(spy).direction;
    expect(ndcPixelCenter(123.5, 568.5)).toEqual(ndcPixelCenter(124, 569));
    expect(tie.x).toBeCloseTo(directionOf(camera, ndcPixelCenter(124, 569)).x, 12);
    expect(Cartesian3.distance(tie, integral)).toBeGreaterThan(1e-4);
    draw.destroy();
  });

  it('T3 1500 km 机位：新旧口径两条射线的落地点相距约 1.2 km（每轴半像素 = 0.001 NDC）', async () => {
    const camera = nadirCamera(1_500_000);
    const draw = makeHarness(camera);
    const spy = spyRay();

    await pickSurface(draw, CENTER[0], CENTER[1]);
    const { origin, direction } = capturedRay(spy);

    const hitNew = Measure.rayEllipsoid(origin, direction);
    const hitOld = Measure.rayEllipsoid(origin, directionOf(camera, ndcLegacy(CENTER[0], CENTER[1])));
    expect(hitNew).not.toBeNull();
    expect(hitOld).not.toBeNull();
    // 手算（球面近似，与椭球解相差 < 0.3%）：0.001·tan30°×1500 km = 0.866 km/轴，
    // 两轴合成 √2 × 0.866 = 1.225 km。
    const gapM = Cartesian3.distance(hitNew!, hitOld!) * EARTH;
    expect(gapM).toBeGreaterThan(1_000);
    expect(gapM).toBeLessThan(1_400);
    draw.destroy();
  });
});
