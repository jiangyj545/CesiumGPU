/**
 * entityClockPlumbing.spec.ts – W3 时间通路（T5）。
 *
 * 离线（无 GPU / 无 DOM）钉死：
 *  ① `Scene.clock` 缺省 null；`Scene.updateDynamicEntities` 未绑定时给可视化器传
 *    `undefined`，绑定后传 `clock.currentTime`；
 *  ② `EntityVisualizer.update(nowSec)` 不传时间：`CallbackProperty` 收到的仍是
 *    `undefined`（旧契约逐位不变，12 个既有 entity*.spec 的回归闸）；
 *  ③ `update(nowSec, time)`：`CallbackProperty` 收到同一个 `JulianDate`；`SampledProperty`
 *    位置按时间求值，cylinder 的 modelMatrix 随采样位置移动；无时间时取首样本（静态求值）；
 *  ④ 未绑定时钟时 `entity.availability` 不判定（静态显示）；绑定时区间外隐藏、区间内显示。
 */
import { describe, expect, it, vi } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity } from '../../src/dataSource/Entity';
import { CallbackProperty, resolveProperty } from '../../src/dataSource/CallbackProperty';
import { SampledProperty, PropertyPackers } from '../../src/dataSource/SampledProperty';
import { TimeInterval } from '../../src/dataSource/TimeInterval';
import { TimeIntervalCollection } from '../../src/dataSource/TimeIntervalCollection';
import { Clock } from '../../src/core/Clock';
import { Scene } from '../../src/scene/Scene';
import { Context } from '../../src/renderer/Context';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { JulianDate } from '../../src/math/JulianDate';
import { Color } from '../../src/math/Color';

vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

const EARTH = 6378137.0;
const t0 = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
const at = (seconds: number): JulianDate => t0.addSeconds(seconds);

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
    canvas: { width: 320, height: 240 },
    preferredFormat: 'bgra8unorm',
    initialized: true,
    deviceLost: false,
    drawingBufferWidth: 320,
    drawingBufferHeight: 240,
    writeBuffer: () => undefined,
    createSampler: () => ({ label: 'stub-sampler' }),
    createShaderModule: () => ({}),
    getCurrentTextureView: () => ({}),
    submit: () => undefined,
    resize: () => undefined,
  } as unknown as Context;
}

function makeVisualizer(collection: EntityCollection) {
  const added: Primitive[] = [];
  const removed: Primitive[] = [];
  const camera = { position: new Cartesian3(1 + 5000 / EARTH, 0, 0), frustum: { fov: 1 } };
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
  const live = (): Primitive[] => added.filter((p) => !removed.includes(p));
  return { visualizer, added, removed, camera, live };
}

describe('① Scene.clock 与 updateDynamicEntities 的时间传递', () => {
  it('缺省 clock === null；未绑定传 undefined，绑定后传 clock.currentTime；同 nowSec 幂等', () => {
    const scene = new Scene(stubContext());
    expect(scene.clock).toBeNull();

    const update = vi.fn();
    (scene as unknown as { _entityVisualizer: unknown })._entityVisualizer = {
      update,
      consumeChange: () => false,
    };

    scene.updateDynamicEntities(1.5);
    expect(update).toHaveBeenCalledTimes(1);
    expect(update).toHaveBeenNthCalledWith(1, 1.5, undefined);

    scene.updateDynamicEntities(1.5); // 同一 nowSec：幂等早退
    expect(update).toHaveBeenCalledTimes(1);

    const clock = new Clock({ currentTime: t0, shouldAnimate: false });
    scene.clock = clock;
    scene.updateDynamicEntities(2);
    expect(update).toHaveBeenNthCalledWith(2, 2, clock.currentTime);

    scene.clock = null;
    scene.updateDynamicEntities(3);
    expect(update).toHaveBeenNthCalledWith(3, 3, undefined);
  });
});

describe('② 不绑时钟：CallbackProperty 收到的仍是 undefined（旧契约不变）', () => {
  it('update(nowSec) 不传时间 → 位置回调收到 undefined；resolveProperty(v) 逐位同旧', () => {
    const seen: unknown[] = [];
    const collection = new EntityCollection();
    const entity = new Entity({
      position: new CallbackProperty((time?: unknown) => {
        seen.push(time);
        return new Cartesian3(1, 0, 0);
      }),
      cylinder: { length: 1000, topRadius: 100, bottomRadius: 100 },
    });
    collection.add(entity);
    const { visualizer } = makeVisualizer(collection);
    visualizer.update(0.1);
    visualizer.update(0.2);
    expect(seen.length).toBeGreaterThanOrEqual(2);
    for (const time of seen) expect(time).toBeUndefined();
    // resolveProperty 单参形式与传 undefined 等价
    const prop = new CallbackProperty((time?: unknown) => time);
    expect(resolveProperty(prop)).toBeUndefined();
    expect(resolveProperty(prop, undefined)).toBeUndefined();
  });
});

describe('③ 绑定时间：CallbackProperty / SampledProperty 按 JulianDate 求值', () => {
  it('回调收到同一个 JulianDate 引用（位置 / 朝向 / polyline.positions / DDC 全部透传）', () => {
    const received: unknown[] = [];
    const collection = new EntityCollection();
    const entity = new Entity({
      position: new CallbackProperty((time?: unknown) => {
        received.push(time);
        return new Cartesian3(1, 0, 0);
      }),
      polyline: {
        positions: new CallbackProperty((time?: unknown) => {
          received.push(time);
          return [new Cartesian3(1, 0, 0), new Cartesian3(0, 1, 0)];
        }),
        color: Color.WHITE,
      },
    });
    collection.add(entity);
    const { visualizer } = makeVisualizer(collection);
    received.length = 0; // 构造期 attach 采样时 _time 尚未设置（旧契约 undefined）
    const t = at(42);
    visualizer.update(0.1, t);
    expect(received.length).toBeGreaterThanOrEqual(2);
    for (const got of received) expect(got).toBe(t);
  });

  it('SampledProperty 位置：cylinder 的 modelMatrix 跟随采样位置；无时间时取首样本', () => {
    const position = new SampledProperty<Cartesian3>(PropertyPackers.cartesian3);
    position.addSample(at(0), new Cartesian3(1, 0, 0));
    position.addSample(at(10), new Cartesian3(0, 1, 0));
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        id: 'mover',
        position,
        cylinder: { length: 1000, topRadius: 100, bottomRadius: 100 },
      })
    );
    const { visualizer, live } = makeVisualizer(collection);

    // 无时间（未绑时钟）→ 首样本 (1, 0, 0)
    visualizer.update(0.1);
    expect(live()).toHaveLength(1);
    let m = live()[0].modelMatrix.values;
    expect(m[12]).toBeCloseTo(1, 9);
    expect(m[13]).toBeCloseTo(0, 9);
    expect(m[14]).toBeCloseTo(0, 9);

    // t0 + 10s → 末样本 (0, 1, 0)：模型矩阵平移列跟着走
    visualizer.update(0.2, at(10));
    m = live()[0].modelMatrix.values;
    expect(m[12]).toBeCloseTo(0, 9);
    expect(m[13]).toBeCloseTo(1, 9);
    expect(m[14]).toBeCloseTo(0, 9);

    // t0 + 5s → 线性中点 (0.5, 0.5, 0)
    visualizer.update(0.3, at(5));
    m = live()[0].modelMatrix.values;
    expect(m[12]).toBeCloseTo(0.5, 9);
    expect(m[13]).toBeCloseTo(0.5, 9);

    // 时间回到 t0 → 回到首样本
    visualizer.update(0.4, at(0));
    m = live()[0].modelMatrix.values;
    expect(m[12]).toBeCloseTo(1, 9);
    expect(m[13]).toBeCloseTo(0, 9);
  });
});

describe('④ availability：未绑时钟静态显示，绑定时按区间显隐', () => {
  function makeAvailabilityEntity(): { collection: EntityCollection; entity: Entity } {
    const availability = new TimeIntervalCollection();
    availability.addInterval(new TimeInterval({ start: at(10), stop: at(20) })); // [10, 20)
    const collection = new EntityCollection();
    const entity = new Entity({
      id: 'timed',
      polygon: {
        hierarchy: {
          positions: [
            new Cartesian3(1, 0, 0),
            new Cartesian3(0.9999, 0.01, 0),
            new Cartesian3(0.9999, 0, 0.01),
          ],
        },
        color: Color.RED,
      },
      availability,
    });
    collection.add(entity);
    return { collection, entity };
  }

  it('无时间（未绑时钟）→ 不判定区间：实体照常显示；isAvailable() 为真', () => {
    const { collection, entity } = makeAvailabilityEntity();
    expect(entity.isAvailable()).toBe(true);
    expect(entity.isAvailable(at(0))).toBe(false);
    expect(entity.isAvailable(at(10))).toBe(true);
    const { visualizer, live } = makeVisualizer(collection);
    visualizer.update(0.1);
    expect(live()).toHaveLength(1);
    expect(live()[0].show).toBe(true);
  });

  it('有时间：区间外 prim.show=false，区间内 true，右端点开（20 外）', () => {
    const { collection } = makeAvailabilityEntity();
    const { visualizer, live } = makeVisualizer(collection);
    visualizer.update(0.1, at(5)); // 区间前
    expect(live()).toHaveLength(1);
    expect(live()[0].show).toBe(false);

    visualizer.update(0.2, at(10)); // 左闭
    expect(live()[0].show).toBe(true);

    visualizer.update(0.3, at(15));
    expect(live()[0].show).toBe(true);

    visualizer.update(0.4, at(20)); // 右开
    expect(live()[0].show).toBe(false);

    visualizer.update(0.5, at(10)); // 回到区间内
    expect(live()[0].show).toBe(true);
  });
});
