/**
 * entityPolygonShow.spec.ts – 引擎契约：polygon 实体图元响应实体总开关
 * `entity.show`（与 polyline / path / cylinder / model 同款门控）。
 *
 * 背景（2026-11-24，54_heatmap3D「显/隐」按钮对多边形无效）：`_buildInto`
 * 把多边形图元放进 entry.primitives 之后再也不随 entity.show 变化，运行时
 * `entity.show = false` 画面不变。本 spec 钉死：
 *   1. show=false → 图元 show === false，切回 true 恢复（opaque / translucent
 *      两条入场路由都覆盖；实体只有 polygon、没有 position 的 54 页形态）；
 *   2. 默认 show=true 行为不变：图元可见，静态多边形不逐帧置脏；
 *   3. 同一实体 polygon + polyline 两者都跟随 entity.show；
 *   4. polyline 的 distanceDisplayCondition / disableDepthTestDistance 门控
 *      不被破坏（与 entity.show 取「与」）。
 *
 * 断言对象是「仍在场的图元」：`Entity.show` 的 setter 会 raise
 * definitionChanged → `_rebuild`（旧图元 remove、新图元重建），所以不能拿
 * 首次建出的图元引用一路断言。GPU-free：Context / host 用记录型桩
 * （同 entityDistanceGates.spec）。
 */
import { describe, expect, it, vi } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity } from '../../src/dataSource/Entity';
import { DistanceDisplayCondition } from '../../src/dataSource/BillboardStyle';
import { Context } from '../../src/renderer/Context';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Color } from '../../src/math/Color';

const EARTH = 6378137.0;
/** 实体位置（lon 0 / lat 0 地表）：polyline 的 DDC / 穿深按相机到它的距离判定。 */
const entityAt = new Cartesian3(1, 0, 0);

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

/** 相机与实体位置相距 distanceMetres（同向径向，纯数值可控）。 */
function cameraAt(distanceMetres: number): Cartesian3 {
  return new Cartesian3(1 + distanceMetres / EARTH, 0, 0);
}

/** 单位球近似经纬度（只关心显隐标志位，与 translucentPolygonHeight.spec 同款）。 */
const onSphere = (lonDeg: number, latDeg: number): Cartesian3 => {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  return new Cartesian3(
    Math.cos(lat) * Math.cos(lon),
    Math.cos(lat) * Math.sin(lon),
    Math.sin(lat)
  );
};

/** 以 (lon, lat) 为中心、半边长 dDeg（度）的 4 角环（54 页热力块同款）。 */
const squareRing = (lon: number, lat: number, dDeg: number): Cartesian3[] => [
  onSphere(lon - dDeg, lat - dDeg),
  onSphere(lon + dDeg, lat - dDeg),
  onSphere(lon + dDeg, lat + dDeg),
  onSphere(lon - dDeg, lat + dDeg),
];

const RING = squareRing(113.5, 28, 0.5);
const OPAQUE_RED = new Color(1, 0, 0, 1);
/** 54 页热力块透明度：alpha < 1 → addTransparentPrimitive（WBOIT）。 */
const TRANSLUCENT_RED = new Color(1, 0, 0, 0.72);

/** 记录型 host：add* 入 added、primitives.remove 入 removed；`live()` = 仍在场的图元。 */
function makeVisualizer(collection: EntityCollection, cameraDistanceMetres = 2000) {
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

/** live() 里的多边形（opaque 路由）；polyline 恒 translucent，借此区分。 */
const polygonOf = (live: Primitive[]): Primitive => {
  const found = live.find((p) => !p.translucent);
  expect(found, 'live 图元里应有 opaque 多边形').toBeDefined();
  return found as Primitive;
};

/** live() 里的折线（恒 translucent）。 */
const polylineOf = (live: Primitive[]): Primitive => {
  const found = live.find((p) => p.translucent);
  expect(found, 'live 图元里应有 translucent 折线').toBeDefined();
  return found as Primitive;
};

describe('polygon 图元跟随实体总开关 entity.show', () => {
  it.each([
    { name: 'opaque（alpha = 1 → addPrimitive）', color: OPAQUE_RED },
    {
      name: 'translucent（alpha = 0.72 → addTransparentPrimitive，54 页热力块同款）',
      color: TRANSLUCENT_RED,
    },
  ])('① $name：show=false → 图元 show === false，切回 true 恢复', ({ color }) => {
    const collection = new EntityCollection();
    // 54 页形态：只有 polygon（height 抬升）+ 颜色，没有 position。
    const entity = new Entity({
      polygon: { hierarchy: { positions: RING }, height: 0.015, color },
    });
    collection.add(entity);
    const { visualizer, live } = makeVisualizer(collection);

    visualizer.update(0.1);
    expect(live()).toHaveLength(1);
    expect(live()[0].show).toBe(true);

    entity.show = false; // definitionChanged → _rebuild：新图元入场即隐藏
    expect(live()).toHaveLength(1); // 旧图元已 remove，新图元在场
    expect(live()[0].show).toBe(false);
    visualizer.update(0.2); // 逐帧门控保持隐藏
    expect(live()).toHaveLength(1);
    expect(live()[0].show).toBe(false);

    entity.show = true; // 切回：恢复显示
    expect(live()).toHaveLength(1);
    expect(live()[0].show).toBe(true);
    visualizer.update(0.3);
    expect(live()).toHaveLength(1);
    expect(live()[0].show).toBe(true);
  });

  it('② 默认 show=true：图元可见，静态多边形不逐帧置脏（行为与现状一致）', () => {
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        polygon: { hierarchy: { positions: RING }, height: 0.015, color: TRANSLUCENT_RED },
      })
    );
    const { visualizer, live } = makeVisualizer(collection);

    visualizer.update(0.1);
    visualizer.consumeChange(); // 清掉初始构建的脏标记
    for (const t of [0.2, 0.3, 0.4]) {
      visualizer.update(t);
      expect(live()).toHaveLength(1);
      expect(live()[0].show).toBe(true);
      expect(visualizer.consumeChange()).toBe(false); // 无变化不置脏（P2-5 按需渲染）
    }
  });

  it('② 显隐切换后场景置脏（P2-5 按需渲染能重绘一帧）', () => {
    const collection = new EntityCollection();
    const entity = new Entity({
      polygon: { hierarchy: { positions: RING }, color: TRANSLUCENT_RED },
    });
    collection.add(entity);
    const { visualizer } = makeVisualizer(collection);
    visualizer.update(0.1);
    visualizer.consumeChange();

    entity.show = false;
    visualizer.update(0.2);
    expect(visualizer.consumeChange()).toBe(true);

    entity.show = true;
    visualizer.update(0.3);
    expect(visualizer.consumeChange()).toBe(true);
  });

  it('反复显隐触发 _rebuild 后，polygon 登记表只含当前在场图元（已销毁图元不残留）', () => {
    const collection = new EntityCollection();
    const entity = new Entity({
      polygon: { hierarchy: { positions: RING }, color: TRANSLUCENT_RED },
    });
    collection.add(entity);
    const { visualizer, added, removed, live } = makeVisualizer(collection);
    visualizer.update(0.1);

    let visible = false;
    for (let i = 0; i < 6; i++) {
      entity.show = visible; // 每次切换都 _rebuild：旧图元 remove、新图元重建
      visualizer.update(0.2 + i * 0.1);
      expect(live()).toHaveLength(1);
      expect(live()[0].show).toBe(visible);
      visible = !visible;
    }
    expect(added).toHaveLength(7); // 初建 1 + 6 次重建
    expect(removed).toHaveLength(6);

    // 逐帧门控遍历的登记表：只应登记仍在场的那 1 个（否则会对已销毁图元写
    // show，且随切换次数无限增长）。
    const registered = (
      visualizer as unknown as {
        _visuals: Map<Entity, { polygonPrimitives: Primitive[] }>;
      }
    )._visuals.get(entity)?.polygonPrimitives;
    expect(registered).toHaveLength(1);
    expect(registered?.[0]).toBe(live()[0]);
  });

  it('③ 同一实体同时有 polygon 与 polyline：两者都跟随 entity.show', () => {
    const collection = new EntityCollection();
    const entity = new Entity({
      position: entityAt,
      polygon: { hierarchy: { positions: RING }, color: OPAQUE_RED }, // opaque
      polyline: { positions: [new Cartesian3(1, 0, 0), new Cartesian3(0, 1, 0)] }, // 恒 translucent
    });
    collection.add(entity);
    const { visualizer, live } = makeVisualizer(collection);

    visualizer.update(0.1);
    expect(live()).toHaveLength(2);
    expect(polygonOf(live()).translucent).toBe(false);
    expect(polylineOf(live()).translucent).toBe(true);
    expect([polygonOf(live()).show, polylineOf(live()).show]).toEqual([true, true]);

    entity.show = false;
    visualizer.update(0.2);
    expect(live()).toHaveLength(2);
    expect([polygonOf(live()).show, polylineOf(live()).show]).toEqual([false, false]);

    entity.show = true;
    visualizer.update(0.3);
    expect(live()).toHaveLength(2);
    expect([polygonOf(live()).show, polylineOf(live()).show]).toEqual([true, true]);
  });
});

describe('④ polyline 的 DDC / 穿深门控不被 polygon 显隐门控破坏', () => {
  /** polygon + polyline（DDC 窗 1–5 km、10 km 内穿深）同实体；相机距实体 cameraDistanceMetres。 */
  const make = (cameraDistanceMetres: number) => {
    const collection = new EntityCollection();
    const entity = new Entity({
      position: entityAt,
      polygon: { hierarchy: { positions: RING }, color: OPAQUE_RED },
      polyline: {
        positions: [new Cartesian3(1, 0, 0), new Cartesian3(0, 1, 0)],
        distanceDisplayCondition: new DistanceDisplayCondition(1000, 5000),
        disableDepthTestDistance: 10_000,
      },
    });
    collection.add(entity);
    const harness = makeVisualizer(collection, cameraDistanceMetres);
    harness.visualizer.update(0.1);
    return { entity, ...harness };
  };

  it('show=true：polyline 窗外（6 km）隐藏 / 窗内（2 km）恢复，polygon 不受 DDC 影响始终可见', () => {
    const { visualizer, camera, live } = make(6000);
    expect(live()).toHaveLength(2);
    expect(polylineOf(live()).show).toBe(false); // 6 km > far 5 km → 窗外
    expect(polygonOf(live()).show).toBe(true);

    camera.position = cameraAt(2000);
    visualizer.update(0.2);
    expect(polylineOf(live()).show).toBe(true);
    expect(polygonOf(live()).show).toBe(true);

    camera.position = cameraAt(6000);
    visualizer.update(0.3);
    expect(polylineOf(live()).show).toBe(false);
    expect(polygonOf(live()).show).toBe(true);
  });

  it('show=false：polyline 即使在 DDC 窗内也隐藏（与 entity.show 取「与」），polygon 同步隐藏', () => {
    const { entity, visualizer, live } = make(2000);
    expect(polylineOf(live()).show).toBe(true); // 窗内 + show=true → 可见

    entity.show = false;
    visualizer.update(0.2);
    expect(live()).toHaveLength(2);
    expect(polylineOf(live()).show).toBe(false);
    expect(polygonOf(live()).show).toBe(false);
  });

  it('穿深标志 disableDepthTestDistance 只随距离变，不被显隐门控改写', () => {
    const { entity, visualizer, camera, live } = make(2000);
    expect(polylineOf(live()).alwaysPassDepth).toBe(true); // 2 km ≤ 10 km → 穿深

    entity.show = false;
    visualizer.update(0.2);
    expect(polylineOf(live()).show).toBe(false);
    expect(polylineOf(live()).alwaysPassDepth).toBe(true); // 隐藏不改写穿深标志

    entity.show = true;
    camera.position = cameraAt(50_000);
    visualizer.update(0.3);
    expect(polylineOf(live()).alwaysPassDepth).toBe(false); // 50 km > 10 km
    expect(polylineOf(live()).show).toBe(false); // 同时也在 DDC 窗外
    expect(polygonOf(live()).show).toBe(true);
  });
});
