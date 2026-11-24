/**
 * entityPolylineShow.spec.ts – 引擎契约：polyline 图元响应实体总开关
 * `entity.show` 与距离门控（distanceDisplayCondition / 穿深），且**不依赖实体
 * `position`**。
 *
 * 背景（2026-11-24）：逐帧门控块原为
 * `if ((ddc || disableDepth !== undefined || !show) && position)`。折线实体
 * 通常只有 `polyline.positions`（GeoJSON LineString、航线等）而没有
 * `position`，于是 `entity.show = false` 不隐藏，DDC / 穿深也不生效。本 spec
 * 钉死：
 *   ① 无 position 的折线实体：show=false → 图元隐藏，切回 true 恢复；
 *   ② 无 position 的折线：DDC 窗外隐藏 / 窗内恢复，穿深标志按距离生效
 *      （距离锚点 = 折线第一个位置，近似）；
 *   ③ 有 position 的折线：显隐 / DDC / 穿深与现状一致（回归）；
 *   ④ 同一实体既有 position 又有 polyline：锚点用 position，不是折线首点。
 *
 * 断言对象是「仍在场的图元」：`Entity.show` 的 setter 会 raise
 * definitionChanged → `_rebuild`（旧图元 remove、新图元重建），所以不能拿
 * 首次建出的图元引用一路断言。GPU-free：Context / host 用记录型桩
 * （同 entityPolygonShow.spec）。
 */
import { describe, expect, it, vi } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity, type PolylineGraphics } from '../../src/dataSource/Entity';
import { CallbackProperty } from '../../src/dataSource/CallbackProperty';
import { DistanceDisplayCondition } from '../../src/dataSource/BillboardStyle';
import { Context } from '../../src/renderer/Context';
import { Cartesian3 } from '../../src/math/Cartesian3';

const EARTH = 6378137.0;
/** 折线第一个位置（lon 0 / lat 0 地表）：无 position 时即距离锚点。 */
const anchorAt = new Cartesian3(1, 0, 0);
/** GeoJSON LineString 形态的折线（首点 = anchorAt）。 */
const LINE = [anchorAt, new Cartesian3(0, 1, 0)];
/** DDC 窗 1–5 km：相机距锚点 2 km 判窗内、6 km 判窗外。 */
const DDC_1KM_5KM = new DistanceDisplayCondition(1000, 5000);

// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，stub 即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

/** Proxy device：任意方法调用返回空对象（Primitive 构造足够，无真实 GPU）。 */
function stubContext(): Context {
  const device = new Proxy(
    {},
    {
      get: (_target, prop) => {
        if (prop === 'queue') {
          return {
            writeBuffer: () => undefined,
            copyExternalImageToTexture: () => undefined,
            writeTexture: () => undefined,
          };
        }
        return () => ({ label: String(prop), destroy: () => undefined });
      },
    }
  ) as unknown as GPUDevice;
  return {
    device,
    writeBuffer: () => undefined,
    createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

/** 相机与折线首点 anchorAt 相距 distanceMetres（同向径向，纯数值可控）。 */
function cameraAt(distanceMetres: number): Cartesian3 {
  return new Cartesian3(1 + distanceMetres / EARTH, 0, 0);
}

/** 无 position 的折线实体（GeoJSON LineString 形态）。 */
const lineEntity = (polyline: PolylineGraphics): Entity => new Entity({ polyline });

/** 可切到「本帧解析为空」的最小 Property 形状（duck-typed，同 entityDistanceGates 的 Callback2Proxy）。 */
class SwitchablePositions {
  current: Cartesian3[] | undefined = LINE;
  getValue(): Cartesian3[] {
    // 「解析为空」超出 PropertyOrValue 的类型约定——边界用例，刻意为之。
    return this.current as Cartesian3[];
  }
}

/** 记录型 host：add* 入 added、primitives.remove 入 removed；`live()` = 仍在场的图元。 */
function makeVisualizer(collection: EntityCollection, cameraDistanceMetres: number) {
  const added: Primitive[] = [];
  const removed: Primitive[] = [];
  const camera = { position: cameraAt(cameraDistanceMetres), frustum: { fov: 1 } };
  const host: EntityVisualizerHost = {
    primitives: {
      remove: (p: Primitive) => {
        removed.push(p);
      },
    } as unknown as PrimitiveCollection,
    addPrimitive: (p) => added.push(p),
    addTransparentPrimitive: (p) => added.push(p),
    camera,
    viewportHeightPx: 800,
  };
  const visualizer = new EntityVisualizer(stubContext(), collection, host);
  /** 仍在场景中的图元（已 remove 的不计），保持入场顺序。 */
  const live = (): Primitive[] => added.filter((p) => !removed.includes(p));
  return { visualizer, added, removed, camera, live };
}

/** 唯一在场的折线图元（本 spec 的实体都只有一条 polyline）。 */
const onlyLine = (live: Primitive[]): Primitive => {
  expect(live, '场上应恰有 1 条折线').toHaveLength(1);
  return live[0];
};

describe('① 无 position 的折线实体跟随实体总开关 entity.show', () => {
  it('① show=false → 图元隐藏，切回 true 恢复', () => {
    const collection = new EntityCollection();
    const entity = lineEntity({ positions: LINE });
    collection.add(entity);
    const { visualizer, live } = makeVisualizer(collection, 2000);

    visualizer.update(0.1);
    expect(onlyLine(live()).show).toBe(true);

    entity.show = false; // definitionChanged → _rebuild：旧图元 remove、新图元入场
    visualizer.update(0.2); // 逐帧门控同步（不依赖 position）
    expect(onlyLine(live()).show).toBe(false);
    visualizer.update(0.3); // 保持隐藏
    expect(onlyLine(live()).show).toBe(false);

    entity.show = true; // 切回：恢复显示
    visualizer.update(0.4);
    expect(onlyLine(live()).show).toBe(true);
  });

  it('① 默认 show=true：静态折线可见且不逐帧置脏；显隐切换置脏（P2-5 按需渲染）', () => {
    const collection = new EntityCollection();
    const entity = lineEntity({ positions: LINE });
    collection.add(entity);
    const { visualizer, live } = makeVisualizer(collection, 2000);
    visualizer.update(0.1);
    visualizer.consumeChange(); // 清掉初始构建的脏标记
    for (const t of [0.2, 0.3, 0.4]) {
      visualizer.update(t);
      expect(onlyLine(live()).show).toBe(true);
      expect(visualizer.consumeChange()).toBe(false); // 无变化不置脏
    }

    entity.show = false;
    visualizer.update(0.5);
    expect(visualizer.consumeChange()).toBe(true);

    entity.show = true;
    visualizer.update(0.6);
    expect(visualizer.consumeChange()).toBe(true);
  });
});

describe('② 无 position 的折线：距离门控以折线首点为锚点', () => {
  it('② distanceDisplayCondition：相机窗外隐藏、窗内恢复', () => {
    const collection = new EntityCollection();
    collection.add(lineEntity({ positions: LINE, distanceDisplayCondition: DDC_1KM_5KM }));
    const { visualizer, camera, live } = makeVisualizer(collection, 6000);

    visualizer.update(0.1);
    expect(onlyLine(live()).show).toBe(false); // 相机到折线首点 6 km > far 5 km → 窗外

    camera.position = cameraAt(2000); // 拉近到窗内
    visualizer.update(0.2);
    expect(onlyLine(live()).show).toBe(true);

    camera.position = cameraAt(6000); // 拉远回窗外
    visualizer.update(0.3);
    expect(onlyLine(live()).show).toBe(false);
  });

  it('② disableDepthTestDistance：穿深标志按相机到折线首点的距离生效', () => {
    const collection = new EntityCollection();
    collection.add(lineEntity({ positions: LINE, disableDepthTestDistance: 10_000 }));
    const { visualizer, camera, live } = makeVisualizer(collection, 2000);

    visualizer.update(0.1);
    expect(onlyLine(live()).alwaysPassDepth).toBe(true); // 2 km ≤ 10 km → 穿深

    camera.position = cameraAt(50_000);
    visualizer.update(0.2);
    expect(onlyLine(live()).alwaysPassDepth).toBe(false); // 50 km > 10 km
    expect(onlyLine(live()).show).toBe(true); // 无 DDC：穿深只改标志，不影响显隐

    // 阈值两侧（不取恰好 10 km：相机位置经 1 + d/EARTH 往返有 ~1e-9 m 舍入）。
    camera.position = cameraAt(9999);
    visualizer.update(0.3);
    expect(onlyLine(live()).alwaysPassDepth).toBe(true);
    camera.position = cameraAt(10_001);
    visualizer.update(0.4);
    expect(onlyLine(live()).alwaysPassDepth).toBe(false);
  });

  it('② 动态 positions（Property）：每帧解析不超过 2 次，锚点复用已解析结果', () => {
    let calls = 0;
    const collection = new EntityCollection();
    collection.add(
      lineEntity({
        // 每次采样返回新数组 → 每帧重建几何（解析次数最多的形态）
        positions: new CallbackProperty(() => {
          calls++;
          return [anchorAt, new Cartesian3(0, 1, 0)];
        }),
        distanceDisplayCondition: DDC_1KM_5KM,
      })
    );
    const { visualizer, camera, live } = makeVisualizer(collection, 2000);
    visualizer.update(0.1);

    for (const t of [0.2, 0.3, 0.4]) {
      calls = 0;
      visualizer.update(t);
      // update 顶部 1 次 + _buildInto 1 次；锚点直接取顶部那次的 positions[0]
      expect(calls).toBeLessThanOrEqual(2);
      expect(onlyLine(live()).show).toBe(true); // 首点距相机 2 km → 窗内
    }

    camera.position = cameraAt(6000);
    calls = 0;
    visualizer.update(0.5);
    expect(calls).toBeLessThanOrEqual(2);
    expect(onlyLine(live()).show).toBe(false); // 动态折线同样按首点距离门控
  });

  it('② 无锚点（positions 本帧解析为空）不抛错：距离门控跳过，show 仍同步', () => {
    const positions = new SwitchablePositions();
    const collection = new EntityCollection();
    const entity = lineEntity({
      positions,
      distanceDisplayCondition: DDC_1KM_5KM,
      disableDepthTestDistance: 10_000,
    });
    collection.add(entity);
    const { visualizer, live } = makeVisualizer(collection, 6000);

    visualizer.update(0.1);
    expect(onlyLine(live()).show).toBe(false); // 有锚点（首点）：6 km 窗外
    expect(onlyLine(live()).alwaysPassDepth).toBe(true); // 6 km ≤ 10 km

    // positions 解析为空：不触发重建（现状），旧图元仍在场，但已无锚点。
    positions.current = undefined;
    expect(() => visualizer.update(0.2)).not.toThrow();
    expect(onlyLine(live()).alwaysPassDepth).toBe(true); // 距离逻辑跳过：标志保持上一帧
    expect(onlyLine(live()).show).toBe(true); // 距离条件无法判定 → 只受 entity.show 门控

    // show 的同步同样不依赖锚点。
    positions.current = LINE;
    entity.show = false; // definitionChanged → _rebuild（positions 有效 → 新图元入场）
    visualizer.update(0.3);
    expect(onlyLine(live()).show).toBe(false);
    positions.current = undefined;
    expect(() => visualizer.update(0.4)).not.toThrow();
    expect(onlyLine(live()).show).toBe(false);
  });
});

describe('③ 有 position 的折线（回归：行为与现状一致）', () => {
  /** position + 折线（DDC 窗 1–5 km、10 km 内穿深）；相机距实体 cameraDistanceMetres。 */
  const make = (cameraDistanceMetres: number) => {
    const collection = new EntityCollection();
    const entity = new Entity({
      position: anchorAt,
      polyline: {
        positions: LINE,
        distanceDisplayCondition: DDC_1KM_5KM,
        disableDepthTestDistance: 10_000,
      },
    });
    collection.add(entity);
    const harness = makeVisualizer(collection, cameraDistanceMetres);
    harness.visualizer.update(0.1);
    return { entity, ...harness };
  };

  it('③ 显隐 / DDC / 穿深与现状一致', () => {
    const { entity, visualizer, camera, live } = make(6000);
    expect(onlyLine(live()).show).toBe(false); // 6 km > far → 窗外
    expect(onlyLine(live()).alwaysPassDepth).toBe(true); // 6 km ≤ 10 km → 穿深

    camera.position = cameraAt(2000); // 窗内恢复
    visualizer.update(0.2);
    expect(onlyLine(live()).show).toBe(true);
    expect(onlyLine(live()).alwaysPassDepth).toBe(true);

    entity.show = false; // 窗内也隐藏（与 entity.show 取「与」）
    visualizer.update(0.3);
    expect(onlyLine(live()).show).toBe(false);
    expect(onlyLine(live()).alwaysPassDepth).toBe(true); // 隐藏不改写穿深标志

    entity.show = true;
    camera.position = cameraAt(50_000);
    visualizer.update(0.4);
    expect(onlyLine(live()).alwaysPassDepth).toBe(false); // 50 km > 10 km
    expect(onlyLine(live()).show).toBe(false); // 同时在 DDC 窗外
  });
});

describe('④ 距离锚点优先级', () => {
  it('④ 同一实体既有 position 又有 polyline：锚点用 position（不是折线首点）', () => {
    // position 距相机 6 km（窗外）；折线首点 (1 + 8 km, 0, 0) 距相机 2 km（窗内）。
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        position: anchorAt,
        polyline: {
          positions: [new Cartesian3(1 + 8000 / EARTH, 0, 0), new Cartesian3(0, 1, 0)],
          distanceDisplayCondition: DDC_1KM_5KM,
        },
      })
    );
    const { visualizer, camera, live } = makeVisualizer(collection, 6000);
    visualizer.update(0.1);
    // 锚点 = position：6 km > far → 窗外（若误取首点会判 2 km 窗内）
    expect(onlyLine(live()).show).toBe(false);

    // 反向：position 距相机 2 km（窗内），折线首点距相机 6 km（窗外）→ 仍可见。
    camera.position = cameraAt(2000);
    visualizer.update(0.2);
    expect(onlyLine(live()).show).toBe(true);
  });
});
