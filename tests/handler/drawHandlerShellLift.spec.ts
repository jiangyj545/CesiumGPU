/**
 * drawHandlerShellLift.spec.ts – DrawHandler 两条拾取路径同语义：命中点一律贴地表
 * （2026-11-26）。
 *
 * 背景：`_pickSurface` 的 GPU 分支曾把 `scene.pick().worldPosition` 原样返回，而挂
 * 地形时影像壳整壳在椭球面以下约 300 m，命中影像就得到一个地下 300 m 的点；回退
 * 分支（射线求交）却会贴地形 / 贴 h = 0——同一次绘制里两条路径给出的「地面」不是
 * 一个面。现在 GPU 分支的结果也过 `_terrainClamp`：有地形贴地形、无地形贴 h = 0。
 *
 * 覆盖：
 *  T9 无地形：GPU 返回壳上点（半径 = 1 − 300/R）→ `_pickSurface` 结果高度 0 ± 1 m；
 *  ② 有地形：同一壳上点 → 贴到地形面（与回退分支一致）；
 *  ③ 幂等：GPU 已返回 h = 0 的点（PickPass 归一后的情形）→ 结果不变；
 *  ④ 公开链路：point 模式单击 → drawEnd 的顶点落在 h = 0；
 *  ⑤ 回退分支同语义：GPU 未命中 → 射线求交结果同样贴地表。
 *
 * 高度口径：引擎的贴地约定是「地表点径向缩放 1 + h / R」（`Measure.clampToTerrain`
 * 与地形网格顶点同式）。径向缩放得到的点，其**大地高**并不等于 h（30.5°N、
 * h = 500 m 时为 499.5687 m，极地为 b/a × h = 498.3236 m——均为手算）。所以
 * 「贴地形 500 m」按径向高 / 与贴地函数输出比对来断言，不拿大地高硬比。
 *
 * 搭桩同 drawHandlerRectangle.spec.ts / drawHandlerDraftReset.spec.ts（最小
 * EventTarget + 真实 ScreenSpaceEventHandler + scene.pick 桩）。期望值为手算，
 * 依据写在各用例注释里。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DrawHandler } from '../../src/handler/DrawHandler';
import type { DrawEndEvent } from '../../src/handler/DrawHandler';
import type { Viewer } from '../../src/core/Viewer';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import { Measure } from '../../src/analysis/Measure';

const EARTH = 6378137.0;
/** 挂地形时的影像壳缩放量（手算：1 − 300 / 6378137 = 0.9999529643217134）。 */
const SHELL_SCALE = 1 - 300 / EARTH;
/** 湖北某地表点（地形数据集所在区域）的经纬度。 */
const LON = 114.3;
const LAT = 30.5;
/** 测试用地形高程（米，`sampleHeight` 的返回值 = 引擎径向约定下的径向高）。 */
const TERRAIN_H = 500;
/** 画布中心：相机桩的天底点，回退分支的射线必中椭球（手算：偏离中心的 (10,20) 打空）。 */
const CENTER: [number, number] = [400, 300];

/** 地表点（真椭球面 h = 0，归一化 ECEF）。 */
function surfacePoint(): Cartesian3 {
  return Cartesian3.fromDegreesNormalized(LON, LAT);
}

/** 同一经纬度在下沉后影像壳上的点：地表点向地心缩到半径 × (1 − 300/R)。 */
function shellPoint(): Cartesian3 {
  const q = surfacePoint();
  return new Cartesian3(q.x * SHELL_SCALE, q.y * SHELL_SCALE, q.z * SHELL_SCALE);
}

/** 归一化 ECEF → 大地经纬度（度）与大地高（米）。 */
function geodetic(p: Cartesian3): { lonDeg: number; latDeg: number; heightM: number } {
  const metres = new Cartesian3(p.x * EARTH, p.y * EARTH, p.z * EARTH);
  const c = Cartographic.fromCartesian(metres);
  return {
    lonDeg: (c.longitude * 180) / Math.PI,
    latDeg: (c.latitude * 180) / Math.PI,
    heightM: c.height * EARTH,
  };
}

/** 引擎径向约定下的径向高（米）：p 相对同方向地表点 q 的半径增量。 */
function radialHeightM(p: Cartesian3, q: Cartesian3): number {
  return (Cartesian3.magnitude(p) / Cartesian3.magnitude(q) - 1) * EARTH;
}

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

/** 等异步拾取的后续（微任务）跑完。 */
function settle(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

interface Harness {
  draw: DrawHandler;
  ends: DrawEndEvent[];
  entities: EntityCollection;
  /** 设定 scene.pick 的返回：给点 = 命中该世界坐标；null = 未命中。 */
  setPick(position: Cartesian3 | null): void;
  /** 鼠标左键单击画布中心（canvas 按下 → window 抬起），并等异步拾取落定。 */
  clickCenter(): Promise<void>;
}

/**
 * 搭 DrawHandler。`terrain` = null 表示无地形层；给出对象即 `terrainLayer`
 * （`sampleHeight(lonDeg, latDeg)`，`Measure.clampToTerrain` 传的是经纬度度数）。
 */
function makeHarness(terrain: { sampleHeight(lon: number, lat: number): number } | null): Harness {
  const canvas = Object.assign(new FakeTarget(), {
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
    clientWidth: 800,
    clientHeight: 600,
  });
  const windowStub = new FakeTarget();
  vi.stubGlobal('window', windowStub); // mousemove / mouseup 监听在 window 上

  let picked: Cartesian3 | null = null;
  // 相机桩：正上方俯视北极（位置 (0,0,2)、朝 −z），画布 800×600、fov 90°。
  // 只为回退分支的射线求交（_rayGlobe）服务：画布中心的光线近 −z（像素中心口径下
  // 偏 (1/600, −1/600)，见 ⑤）必中椭球面。
  const camera = {
    position: new Cartesian3(0, 0, 2),
    direction: new Cartesian3(0, 0, -1),
    right: new Cartesian3(1, 0, 0),
    up: new Cartesian3(0, 1, 0),
    frustum: { fov: Math.PI / 2, aspectRatio: 800 / 600 },
  };
  const entities = new EntityCollection();
  const viewer = {
    canvas,
    camera,
    drawMode: false,
    scene: {
      entities,
      // 拾取桩：返回用例设定的世界坐标（模拟 GPU 拾取读到的那一点）。
      pick: async () => (picked === null ? null : { worldPosition: picked }),
    },
    globe: { terrainLayer: terrain },
  };
  const draw = new DrawHandler(viewer as unknown as Viewer);
  const ends: DrawEndEvent[] = [];
  draw.drawEnd.addListener((e: DrawEndEvent) => {
    ends.push(e);
  });

  return {
    draw,
    ends,
    entities,
    setPick(position) { picked = position; },
    async clickCenter() {
      canvas.dispatch('mousedown', mouseEvent(0, CENTER[0], CENTER[1]));
      windowStub.dispatch('mouseup', mouseEvent(0, CENTER[0], CENTER[1]));
      await settle();
    },
  };
}

/** 直接调私有 `_pickSurface`（两条拾取路径的汇合点；先例：pickViewport.spec.ts 调私有方法）。 */
function pickSurface(draw: DrawHandler): Promise<Cartesian3 | null> {
  return (draw as unknown as {
    _pickSurface(pos: { x: number; y: number }): Promise<Cartesian3 | null>;
  })._pickSurface({ x: CENTER[0], y: CENTER[1] });
}

describe('DrawHandler：GPU 拾取分支也贴地表（与回退分支同语义）', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('T9 无地形：GPU 返回壳上点（半径 1 − 300/R）→ _pickSurface 结果高度 0 ± 1 m', async () => {
    const h = makeHarness(null);
    // 输入自检：壳上点在地下约 300 m（手算大地高 −299.74 m）——旧实现原样返回它。
    expect(Math.abs(geodetic(shellPoint()).heightM + 300)).toBeLessThan(1);

    const shell = shellPoint();
    h.setPick(shell);
    const picked = await pickSurface(h.draw);
    expect(picked).not.toBeNull();
    const geo = geodetic(picked!);
    // 任务书口径 ±1 m；输入是 f64，贴地往返只有舍入级误差（手算高度残差 0 m）。
    expect(Math.abs(geo.heightM)).toBeLessThan(1);
    expect(Math.abs(geo.heightM)).toBeLessThan(1e-3);
    // 径向缩放不改变方向：经纬度不变（手算残差 ~1e-14°）。
    expect(Math.abs(geo.lonDeg - LON)).toBeLessThan(1e-9);
    expect(Math.abs(geo.latDeg - LAT)).toBeLessThan(1e-9);
    // 输入对象未被就地改写：仍是地下 300 m 的壳上点；返回的是另一个对象。
    expect(Cartesian3.distance(shell, surfacePoint())).toBeGreaterThan(200 / EARTH);
    expect(picked).not.toBe(shell);
    h.draw.destroy();
  });

  it('② 有地形：同一壳上点 → 贴到地形面（径向高 500 m），与回退分支一致', async () => {
    const h = makeHarness({ sampleHeight: () => TERRAIN_H });
    h.setPick(shellPoint());
    const picked = await pickSurface(h.draw);
    const q = surfacePoint();

    // 引擎径向约定：结果 = 地表点 × (1 + h/R)，径向高恰为 500 m（手算 5.000000e+2）。
    expect(radialHeightM(picked!, q)).toBeCloseTo(TERRAIN_H, 6);
    expect(Math.abs(radialHeightM(picked!, q) - TERRAIN_H)).toBeLessThan(1e-6);
    // 与引擎贴地函数对同一地表点的输出逐位级一致（手算距离 ≈ 2e-16）。
    const reference = Measure.clampToTerrain(q, () => TERRAIN_H);
    expect(Cartesian3.distance(picked!, reference)).toBeLessThan(1e-12);
    // 大地高按径向约定换算：手算 499.5687 m（不等于 500，口径见文件头）。
    expect(geodetic(picked!).heightM).toBeCloseTo(499.5687, 3);
    // 既不是旧实现的地下 300 m，也不是无地形的 h = 0。
    expect(geodetic(picked!).heightM).toBeGreaterThan(400);
    h.draw.destroy();
  });

  it('③ 幂等：GPU 已返回 h = 0 的点（PickPass 归一后的情形）→ 结果不变（距离 < 1e-12）', async () => {
    const h = makeHarness(null);
    const normalized = surfacePoint();
    h.setPick(normalized);
    const picked = await pickSurface(h.draw);
    // 手算：clampToTerrain 对真椭球面点的往返距离 ≈ 2e-16（归一化单位）。
    expect(Cartesian3.distance(picked!, normalized)).toBeLessThan(1e-12);
    // 不是同一个对象：返回的是贴地后的新点，输入未被就地改写。
    expect(picked).not.toBe(normalized);
    h.draw.destroy();
  });

  it('④ 公开链路：point 模式单击 → drawEnd 的顶点落在 h = 0，实体照常入库', async () => {
    const h = makeHarness(null);
    h.setPick(shellPoint());
    h.draw.start('point');
    await h.clickCenter();

    expect(h.ends).toHaveLength(1);
    expect(h.ends[0].positions).toHaveLength(1);
    // 手算：无地形时贴地结果高度残差 0 m。
    expect(Math.abs(geodetic(h.ends[0].positions[0]).heightM)).toBeLessThan(1);
    expect(h.entities.length).toBe(1);
    expect(h.entities.values[0].name).toBe('draw-point');
    h.draw.destroy();
  });

  it('⑤ 回退分支同语义：GPU 未命中 → 射线求交结果同样贴地表（无地形 h = 0，有地形 = 径向高 500 m）', async () => {
    // 回退分支按像素中心口径取射线（2026-11-27，与 PickPass 的 Math.round 选纹素同语义）：
    // 画布中心 (400, 300) → 像素中心 (400.5, 300.5) → ndcX = ((400 + 0.5) / 800) × 2 − 1 = 1/800；
    // ndcY = 1 − ((300 + 0.5) / 600) × 2 = −1/600。
    // 2026-12-03 起 fov 采用 Cesium 规则（60°/90° 作用于宽高较大边）：桩 fov 90°、aspect 4/3 ≥ 1 →
    // tanHalfFovX = tan45° = 1、tanHalfFovY = 1 / (4/3) = 3/4 → 方向 (1/800·1, −1/600·3/4, −1) =
    // (1/800, −1/800, −1)（旧纵向口径为 (1/600, −1/600, −1)）。相机桩在 (0, 0, 2)。与椭球
    // x² + y² + (z / ρ)² = 1 的近交点按 Measure.rayEllipsoid 同式的独立脚本复算到 17 位（归一化 ECEF）：
    const centerHit = new Cartesian3(
      0.001254192972998883, -0.001254192972998883, 0.9966456216008936,
    );

    const flat = makeHarness(null);
    flat.setPick(null);
    const flatHit = await pickSurface(flat.draw);
    expect(flatHit).not.toBeNull();
    // 命中点本来就在 h = 0；再贴一次只差舍入（手算距离 ~1e-16、大地高 0 m）。
    expect(Cartesian3.distance(flatHit!, centerHit)).toBeLessThan(1e-12);
    expect(Math.abs(geodetic(flatHit!).heightM)).toBeLessThan(1e-3);
    flat.draw.destroy();

    const raised = makeHarness({ sampleHeight: () => TERRAIN_H });
    raised.setPick(null);
    const raisedHit = await pickSurface(raised.draw);
    // 手算：近极点（大地纬度 89.86°）处径向贴 500 m 的大地高 ≈ b/a × 500 = 498.3236 m
    // （与正极点相差 < 1e-4 m）。
    const reference = Measure.clampToTerrain(centerHit, () => TERRAIN_H);
    expect(Cartesian3.distance(raisedHit!, reference)).toBeLessThan(1e-12);
    expect(geodetic(raisedHit!).heightM).toBeCloseTo(498.3236, 3);
    raised.draw.destroy();
  });
});
