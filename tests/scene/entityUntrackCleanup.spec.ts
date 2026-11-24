/**
 * entityUntrackCleanup.spec.ts – 引擎契约：实体离开集合（`_untrack`）后，它
 * 名下的全部图元都从场景移除，**包括 cylinder 柱体图元**。
 *
 * 背景（2026-11-24）：柱体由 `_updateCylinder` 直接挂进 `host.primitives`
 * （不在 `entry.primitives` 里），`_untrack` 原先只移除 `entry.primitives` /
 * model / flowArrow / pathPrimitive，漏了 `entry.cylinderPrimitive`——实体从
 * 集合移除后柱体留在场景里。本 spec 钉死：
 *   ① 带 cylinder 的实体移除后 `host.primitives` 不再有该柱体，同实体的
 *      polygon / polyline 一并移除（回归）；
 *   ② `visualizer.destroy()` 同样回收柱体；
 *   ③ `definitionChanged → _rebuild` 不动柱体：柱体只随尺寸签名在
 *      `_updateCylinder` 内重建，_rebuild 若跟着移除会让它整段消失。
 *
 * `host.primitives` 用真 `PrimitiveCollection`（add / remove / contains /
 * length 可直接断言；remove 会 destroy 图元——Context 用 Proxy device 桩，
 * GPU-free，同 entityPolygonShow.spec）。
 */
import { describe, expect, it, vi } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity, type CylinderGraphics } from '../../src/dataSource/Entity';
import { Context } from '../../src/renderer/Context';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Color } from '../../src/math/Color';

const EARTH = 6378137.0;
const entityAt = new Cartesian3(1, 0, 0);
const OPAQUE_RED = new Color(1, 0, 0, 1);

// node 无 WebGPU 全局：Primitive 构造只读 usage 位标志常量，stub 即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

/** Proxy device：任意方法调用返回空对象（Primitive 构造 / destroy 足够，无真实 GPU）。 */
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

/** 单位球近似经纬度（只关心图元增删，与 entityPolygonShow.spec 同款）。 */
const onSphere = (lonDeg: number, latDeg: number): Cartesian3 => {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  return new Cartesian3(
    Math.cos(lat) * Math.cos(lon),
    Math.cos(lat) * Math.sin(lon),
    Math.sin(lat)
  );
};

/** 以 (113, 28) 为中心、半边长 0.5° 的 4 角环。 */
const RING = [
  onSphere(112.5, 27.5),
  onSphere(113.5, 27.5),
  onSphere(113.5, 28.5),
  onSphere(112.5, 28.5),
];

/** polygon + polyline + cylinder 三图元实体（柱体需要 position 才会建）。 */
function makeEntity(): { entity: Entity; cylinderGraphics: CylinderGraphics } {
  const cylinderGraphics: CylinderGraphics = { length: 100, topRadius: 0, bottomRadius: 20 };
  const entity = new Entity({
    position: entityAt,
    polygon: { hierarchy: { positions: RING }, color: OPAQUE_RED }, // opaque
    polyline: { positions: [entityAt, new Cartesian3(0, 1, 0)] }, // 恒 translucent
    cylinder: cylinderGraphics, // 恒 translucent
  });
  return { entity, cylinderGraphics };
}

/** host：primitives 用真集合；add* 同 Scene——入场即进集合，并按序记入 added。 */
function makeVisualizer(collection: EntityCollection) {
  const primitives = new PrimitiveCollection();
  const added: Primitive[] = [];
  const host: EntityVisualizerHost = {
    primitives,
    addPrimitive: (p) => {
      added.push(p);
      primitives.add(p);
    },
    addTransparentPrimitive: (p) => {
      added.push(p);
      primitives.add(p);
    },
    camera: { position: new Cartesian3(1 + 2000 / EARTH, 0, 0), frustum: { fov: 1 } },
    viewportHeightPx: 800,
  };
  return { visualizer: new EntityVisualizer(stubContext(), collection, host), primitives, added };
}

/** 取出唯一满足条件的图元（缺失即断言失败）。 */
function pick(prims: Primitive[], predicate: (p: Primitive) => boolean, what: string): Primitive {
  const found = prims.find(predicate);
  expect(found, `应有${what}`).toBeDefined();
  return found as Primitive;
}

/** 建好并跑一帧，返回三类图元：polygon / polyline 在 _track 建（polygon 先、opaque），柱体在首帧 update 建。 */
function buildAll() {
  const collection = new EntityCollection();
  const { entity, cylinderGraphics } = makeEntity();
  collection.add(entity);
  const harness = makeVisualizer(collection);
  const builtAtTrack = harness.added.length;
  harness.visualizer.update(0.1);

  expect(builtAtTrack).toBe(2);
  expect(harness.added).toHaveLength(3);
  const polygon = pick(harness.added.slice(0, builtAtTrack), (p) => !p.translucent, 'opaque 多边形');
  const polyline = pick(harness.added.slice(0, builtAtTrack), (p) => p.translucent, 'translucent 折线');
  const cylinder = pick(harness.added.slice(builtAtTrack), (p) => p.translucent, '柱体');
  expect(harness.primitives.length).toBe(3);
  return { collection, entity, cylinderGraphics, ...harness, polygon, polyline, cylinder };
}

describe('实体离开集合后的图元清理（_untrack）', () => {
  it('① 带 cylinder 的实体从集合移除后，柱体不再留在 host.primitives（polygon / polyline 一并移除）', () => {
    const { collection, entity, visualizer, primitives, polygon, polyline, cylinder } = buildAll();
    expect(primitives.contains(cylinder)).toBe(true);
    expect(visualizer.visualCount).toBe(1);

    expect(collection.remove(entity)).toBe(true);

    expect(primitives.length).toBe(0);
    expect(primitives.contains(cylinder)).toBe(false);
    expect(primitives.contains(polygon)).toBe(false);
    expect(primitives.contains(polyline)).toBe(false);
    expect(visualizer.visualCount).toBe(0);

    visualizer.update(0.2); // 已移除实体不再逐帧更新：无新增、不抛错
    expect(primitives.length).toBe(0);
  });

  it('① 反复加入 / 移除：每轮柱体都被回收，场景图元数回到 0', () => {
    const collection = new EntityCollection();
    const { entity } = makeEntity();
    const { visualizer, primitives } = makeVisualizer(collection);
    for (let round = 0; round < 3; round++) {
      collection.add(entity);
      visualizer.update(0.1 + round * 0.2);
      expect(primitives.length).toBe(3); // polygon + polyline + cylinder

      collection.remove(entity);
      expect(primitives.length).toBe(0);
    }
  });

  it('② visualizer.destroy() 同样回收柱体图元', () => {
    const { visualizer, primitives, polygon, polyline, cylinder } = buildAll();

    visualizer.destroy();

    expect(primitives.length).toBe(0);
    for (const p of [polygon, polyline, cylinder]) {
      expect(primitives.contains(p)).toBe(false);
    }
    expect(visualizer.visualCount).toBe(0);
  });
});

describe('柱体生命周期归 _updateCylinder 自管（_rebuild 不插手）', () => {
  it('③ definitionChanged → _rebuild 只重建 polygon / polyline，不动柱体（不重复移除）', () => {
    const { entity, visualizer, primitives, added, cylinder } = buildAll();

    entity.show = false; // definitionChanged → _rebuild
    visualizer.update(0.2);
    expect(added).toHaveLength(5); // 仅 polygon + polyline 各重建一次
    expect(primitives.length).toBe(3);
    expect(primitives.contains(cylinder)).toBe(true); // 同一个柱体图元仍在场
    expect(cylinder.show).toBe(false); // entity.show 门控对柱体照常生效

    entity.show = true;
    visualizer.update(0.3);
    expect(primitives.contains(cylinder)).toBe(true);
    expect(cylinder.show).toBe(true);
  });

  it('③ 柱体尺寸变化 → _updateCylinder 自己移除旧柱体再建新柱体（场景里始终只有 1 个）', () => {
    const { cylinderGraphics, visualizer, primitives, added, cylinder } = buildAll();

    cylinderGraphics.length = 200; // 逐帧轮询签名变化，无需 definitionChanged
    visualizer.update(0.2);

    expect(primitives.contains(cylinder)).toBe(false); // 旧柱体已移除
    expect(added).toHaveLength(4); // 只新增 1 个柱体
    expect(primitives.length).toBe(3); // polygon + polyline + 新柱体
  });
});
