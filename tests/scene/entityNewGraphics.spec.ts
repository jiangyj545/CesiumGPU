/**
 * entityNewGraphics.spec.ts – W3 Entity 六图元 + availability（T6）。
 *
 * 离线（记录型 host，无 GPU）钉死：
 *  ① 六图元各建出 1 个 Primitive（billboard 无几何、由 OverlayPass 画）；
 *  ② wall 双面可见 = 几何双面（索引数 = 2 × 单面，opaque 走 cullMode 'back' 管线的两向都可见）；
 *  ③ availability 外 `prim.show=false`、区间内恢复（绑定时）；未绑定时静态显示；
 *  ④ ellipsoid / box 的 modelMatrix = ENU(position) × orientation，动态 position 逐帧跟随；
 *  ⑤ 贴地墙：heightReference 'clampToGround' 时高度相对地形（采样值 + 给定高度）；
 *  ⑥ 坏属性类型（长度不匹配 / 非数组 / 非有限）不抛错、不建图元；extrudedHeight 只警告一次。
 *
 * 红-proof：把 `_entityVisible` 临时改回 `entity.show !== false`（去掉 isAvailable）→ ③ 必红。
 */
import { describe, expect, it, vi } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity } from '../../src/dataSource/Entity';
import { CallbackProperty } from '../../src/dataSource/CallbackProperty';
import { SampledProperty, PropertyPackers } from '../../src/dataSource/SampledProperty';
import { TimeInterval } from '../../src/dataSource/TimeInterval';
import { TimeIntervalCollection } from '../../src/dataSource/TimeIntervalCollection';
import { WallGeometry } from '../../src/geometry/WallGeometry';
import { Context } from '../../src/renderer/Context';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Color } from '../../src/math/Color';
import { JulianDate } from '../../src/math/JulianDate';

vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});

const EARTH = 6378137.0;
const t0 = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
const at = (seconds: number): JulianDate => t0.addSeconds(seconds);

function stubContext(bufferWrites?: Map<object, ArrayBufferView>): Context {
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
    drawingBufferHeight: 800,
    writeBuffer: (buffer: object, _offset: number, data: ArrayBufferView) => {
      if (bufferWrites && buffer !== null && typeof buffer === 'object') bufferWrites.set(buffer, data);
    },
    createSampler: () => ({ label: 'stub-sampler' }),
  } as unknown as Context;
}

function makeVisualizer(collection: EntityCollection) {
  const opaque: Primitive[] = [];
  const translucent: Primitive[] = [];
  const removed: Primitive[] = [];
  /** 图元各 GPUBuffer 最后一次下发的数据（按 buffer 身份），供几何断言取回顶点。 */
  const bufferWrites = new Map<object, ArrayBufferView>();
  const camera = { position: new Cartesian3(1 + 5000 / EARTH, 0, 0), frustum: { fov: 1 } };
  const host: EntityVisualizerHost = {
    primitives: {
      remove: (p: Primitive) => {
        removed.push(p);
      },
    } as unknown as PrimitiveCollection,
    addPrimitive: (p) => opaque.push(p),
    addTransparentPrimitive: (p) => translucent.push(p),
    camera,
    viewportHeightPx: 800,
  };
  const visualizer = new EntityVisualizer(stubContext(bufferWrites), collection, host);
  const live = (): Primitive[] => [...opaque, ...translucent].filter((p) => !removed.includes(p));
  return { visualizer, opaque, translucent, removed, camera, live, bufferWrites };
}

const indexCountOf = (primitive: Primitive): number =>
  (primitive as unknown as { _indexCount: number })._indexCount;
/** 图元构造时上传的交错顶点（pos3 / normal3 / uv2，stride 8）。 */
const verticesOf = (primitive: Primitive, bufferWrites: Map<object, ArrayBufferView>): Float32Array =>
  bufferWrites.get((primitive as unknown as { _vertexBuffer: object })._vertexBuffer) as Float32Array;

const equator = (lonDeg: number): Cartesian3 => Cartesian3.fromDegreesNormalized(lonDeg, 0, 0);
const RED = new Color(1, 0, 0, 1);
const HALF_RED = new Color(1, 0, 0, 0.5);
const availability = (): TimeIntervalCollection => {
  const col = new TimeIntervalCollection();
  col.addInterval(new TimeInterval({ start: at(10), stop: at(20) }));
  return col;
};

describe('① 六图元各建出 1 个 Primitive', () => {
  it('wall：1 个 opaque 图元；双面 = 几何索引翻倍（4 位置 → 36 索引，单面 18）', () => {
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        wall: {
          positions: [equator(0), equator(0.01), equator(0.02), equator(0.03)],
          minimumHeights: 0,
          maximumHeights: 1000,
          color: RED,
        },
      })
    );
    const { visualizer, live, opaque, translucent } = makeVisualizer(collection);
    expect(live()).toHaveLength(1);
    expect(opaque).toHaveLength(1);
    expect(translucent).toHaveLength(0);
    expect(live()[0].translucent).toBe(false);
    expect(live()[0].show).toBe(true);
    // 双面可见：不透明管线 cullMode 'back'，靠几何里两份反向面（36 = 2 × 18）
    expect(indexCountOf(live()[0])).toBe(36);
    // 对照：同输入单面几何 18 索引
    const single = WallGeometry.createGeometry({
      positions: [equator(0), equator(0.01), equator(0.02), equator(0.03)],
      minimumHeights: 0, maximumHeights: 1000, doubleSided: false,
    });
    expect(single.indexCount).toBe(18);
    visualizer.update(0.1);
    expect(live()[0].show).toBe(true);
  });

  it('wall 半透明 → 走透明路由（WBOIT，cullMode none）', () => {
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        wall: {
          positions: [equator(0), equator(0.01), equator(0.02)],
          minimumHeights: 0,
          maximumHeights: 500,
          color: HALF_RED,
        },
      })
    );
    const { live, opaque, translucent } = makeVisualizer(collection);
    expect(live()).toHaveLength(1);
    expect(translucent).toHaveLength(1);
    expect(opaque).toHaveLength(0);
    expect(live()[0].translucent).toBe(true);
    // 半透明面双面几何仍为 2 份（2 × 12）
    expect(indexCountOf(live()[0])).toBe(24);
  });

  it('corridor：1 个 opaque 图元，3 位置 → 12 索引（2 段 × 2 三角）', () => {
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        corridor: {
          positions: [equator(0), equator(0.01), equator(0.02)],
          width: 500,
          color: RED,
        },
      })
    );
    const { live } = makeVisualizer(collection);
    expect(live()).toHaveLength(1);
    expect(live()[0].translucent).toBe(false);
    expect(indexCountOf(live()[0])).toBe(12);
  });

  it('rectangle：1 个 opaque 图元（度坐标 + 米高度）', () => {
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        rectangle: {
          coordinates: { west: 0, south: 0, east: 0.02, north: 0.01 },
          height: 0,
          color: RED,
        },
      })
    );
    const { live, opaque } = makeVisualizer(collection);
    expect(live()).toHaveLength(1);
    expect(opaque).toHaveLength(1);
    expect(indexCountOf(live()[0])).toBeGreaterThan(0);
  });

  it('D10：1°×1° rectangle 细分 25×25（≤0.04° 格），网格中点弦高 < 1.5 m 地表深度偏置', () => {
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        rectangle: {
          coordinates: { west: 0, south: 0, east: 1, north: 1 },
          height: 0,
          color: RED,
        },
      })
    );
    const { live, bufferWrites } = makeVisualizer(collection);
    expect(live()).toHaveLength(1);
    const prim = live()[0];
    const indexCount = indexCountOf(prim);
    const subdivisions = Math.round(Math.sqrt(indexCount / 6));
    expect(subdivisions).toBe(25);
    expect(indexCount).toBe(25 * 25 * 6);
    const vertices = verticesOf(prim, bufferWrites);
    expect(vertices.length / 8).toBe(26 * 26);
    // 每格 4 角平均 = 弦面中点；沿径向缩放到椭球面的距离即弦高。
    const cols = 26;
    const bOverA = 6356752.3142 / 6378137.0;
    let maxSagM = 0;
    for (let row = 0; row < 25; row++) {
      for (let col = 0; col < 25; col++) {
        const a = row * cols + col;
        const b = a + cols;
        const mx = (vertices[a * 8] + vertices[(a + 1) * 8] + vertices[b * 8] + vertices[(b + 1) * 8]) / 4;
        const my =
          (vertices[a * 8 + 1] + vertices[(a + 1) * 8 + 1] + vertices[b * 8 + 1] + vertices[(b + 1) * 8 + 1]) / 4;
        const mz =
          (vertices[a * 8 + 2] + vertices[(a + 1) * 8 + 2] + vertices[b * 8 + 2] + vertices[(b + 1) * 8 + 2]) / 4;
        const surfaceScale = 1 / Math.sqrt(mx * mx + my * my + (mz / bOverA) ** 2);
        const sagM = (surfaceScale - 1) * Math.hypot(mx, my, mz) * EARTH;
        maxSagM = Math.max(maxSagM, sagM);
      }
    }
    expect(maxSagM).toBeGreaterThan(0);
    expect(maxSagM).toBeLessThan(1.5);
  });

  it('ellipsoid：1 个图元，modelMatrix 平移 = 实体位置（position 改后矩阵跟随）', () => {
    const position = new Cartesian3(1, 0, 0);
    const collection = new EntityCollection();
    const entity = new Entity({
      id: 'ball',
      position,
      ellipsoid: { radii: new Cartesian3(1000, 1000, 1000), color: RED },
    });
    collection.add(entity);
    const { visualizer, live } = makeVisualizer(collection);
    expect(live()).toHaveLength(1);
    visualizer.update(0.1);
    const m = live()[0].modelMatrix.values;
    expect(m[12]).toBeCloseTo(position.x, 9);
    expect(m[13]).toBeCloseTo(position.y, 9);
    expect(m[14]).toBeCloseTo(position.z, 9);
    expect(live()[0].show).toBe(true);
    // 动态：改 position 后再 update，矩阵平移跟随新位置
    entity.position = new Cartesian3(0, 1, 0);
    visualizer.update(0.2);
    const m2 = live()[0].modelMatrix.values;
    expect(m2[12]).toBeCloseTo(0, 9);
    expect(m2[13]).toBeCloseTo(1, 9);
    expect(m2[14]).toBeCloseTo(0, 9);
  });

  it('box：1 个 opaque 图元（12 三角形 = 36 索引），modelMatrix 平移 = 实体位置', () => {
    const position = new Cartesian3(0.8, 0.6, 0);
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        id: 'crate',
        position,
        box: { dimensions: new Cartesian3(300, 200, 100), color: RED },
      })
    );
    const { visualizer, live, opaque } = makeVisualizer(collection);
    expect(live()).toHaveLength(1);
    expect(opaque).toHaveLength(1);
    expect(indexCountOf(live()[0])).toBe(36);
    visualizer.update(0.1);
    const m = live()[0].modelMatrix.values;
    // Matrix4 分量为 f32 精度（0.8 → 0.8000000119…），按 6 位断言
    expect(m[12]).toBeCloseTo(position.x, 6);
    expect(m[13]).toBeCloseTo(position.y, 6);
    expect(m[14]).toBeCloseTo(position.z, 6);
  });

  it('billboard：不建世界空间图元（由 OverlayPass 屏幕空间绘制）', () => {
    const collection = new EntityCollection();
    const entity = new Entity({
      position: new Cartesian3(1, 0, 0),
      billboard: { image: 'icon.png', scale: 2 },
    });
    collection.add(entity);
    const { visualizer, live } = makeVisualizer(collection);
    visualizer.update(0.1);
    expect(live()).toHaveLength(0);
    expect(entity.billboard?.image).toBe('icon.png');
  });
});

describe('② ellipsoid / box 动态位置与朝向逐帧跟随', () => {
  it('CallbackProperty 位置：回调收到 undefined（未绑定）/ JulianDate（绑定），矩阵随之变化', () => {
    const posProp = new CallbackProperty((time?: unknown) => {
      // 未绑定时回调收到 undefined；绑定时收到 JulianDate，换算成相对 t0 的秒数
      const s = time instanceof JulianDate ? time.secondsDifference(t0) : 0;
      return new Cartesian3(1, s * 1e-6, 0);
    });
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        position: posProp,
        ellipsoid: { radii: new Cartesian3(100, 100, 100), color: RED },
      })
    );
    const { visualizer, live } = makeVisualizer(collection);
    visualizer.update(0.1);
    expect(live()[0].modelMatrix.values[13]).toBeCloseTo(0, 7);
    visualizer.update(0.2, at(20)); // 20 s → y = 2e-5
    expect(live()[0].modelMatrix.values[13]).toBeCloseTo(2e-5, 7);
  });

  it('SampledProperty 位置：box 的矩阵平移随时间在样本间线性移动', () => {
    const sampled = new SampledProperty<Cartesian3>(PropertyPackers.cartesian3);
    sampled.addSample(at(0), new Cartesian3(1, 0, 0));
    sampled.addSample(at(10), new Cartesian3(1, 2e-5, 0));
    const collection = new EntityCollection();
    collection.add(
      new Entity({
        position: sampled,
        box: { dimensions: new Cartesian3(10, 10, 10), color: RED },
      })
    );
    const { visualizer, live } = makeVisualizer(collection);
    visualizer.update(0.1, at(0));
    expect(live()[0].modelMatrix.values[13]).toBeCloseTo(0, 7);
    visualizer.update(0.2, at(5));
    expect(live()[0].modelMatrix.values[13]).toBeCloseTo(1e-5, 7);
    visualizer.update(0.3, at(10));
    expect(live()[0].modelMatrix.values[13]).toBeCloseTo(2e-5, 7);
  });
});

describe('③ availability 显隐门控', () => {
  const graphics = {
    wall: () => ({
      wall: {
        positions: [equator(0), equator(0.01), equator(0.02)],
        minimumHeights: 0, maximumHeights: 100, color: RED,
      },
    }),
    corridor: () => ({
      corridor: { positions: [equator(0), equator(0.01)], width: 100, color: RED },
    }),
    rectangle: () => ({
      rectangle: { coordinates: { west: 0, south: 0, east: 0.01, north: 0.01 }, color: RED },
    }),
    ellipsoid: () => ({
      position: new Cartesian3(1, 0, 0),
      ellipsoid: { radii: new Cartesian3(100, 100, 100), color: RED },
    }),
    box: () => ({
      position: new Cartesian3(1, 0, 0),
      box: { dimensions: new Cartesian3(100, 100, 100), color: RED },
    }),
  } as const;

  for (const [name, makeGraphics] of Object.entries(graphics)) {
    it(`${name}：区间外 prim.show=false、区间内 true、右端点开；未绑时钟静态显示`, () => {
      const collection = new EntityCollection();
      collection.add(new Entity({ ...makeGraphics(), availability: availability() }));
      const { visualizer, live } = makeVisualizer(collection);
      expect(live()).toHaveLength(1);

      visualizer.update(0.1); // 无时间：不判定区间
      expect(live()[0].show).toBe(true);

      visualizer.update(0.2, at(5)); // 区间前
      expect(live()[0].show).toBe(false);

      visualizer.update(0.3, at(10)); // 左闭
      expect(live()[0].show).toBe(true);

      visualizer.update(0.4, at(20)); // 右开
      expect(live()[0].show).toBe(false);

      visualizer.update(0.5, at(19.5));
      expect(live()[0].show).toBe(true);
    });
  }

  it('同帧重建（entity.show 切换触发 definitionChanged）沿用上次的时间门控（不闪现）', () => {
    const collection = new EntityCollection();
    const entity = new Entity({
      rectangle: { coordinates: { west: 0, south: 0, east: 0.01, north: 0.01 }, color: RED },
      availability: availability(),
    });
    collection.add(entity);
    const { visualizer, live } = makeVisualizer(collection);
    visualizer.update(0.1, at(5)); // 区间外
    expect(live()[0].show).toBe(false);

    entity.show = false; // definitionChanged → _rebuild：沿用 _time = at(5)
    expect(live()).toHaveLength(1);
    expect(live()[0].show).toBe(false);

    entity.show = true; // show 恢复但仍在区间外 → 仍隐藏
    expect(live()[0].show).toBe(false);

    visualizer.update(0.2, at(15)); // 区间内
    expect(live()[0].show).toBe(true);
  });
});

describe('④ 贴地墙（heightReference: clampToGround）', () => {
  it('高度相对地形：采样值 + 给定高度（bottom = 地形，top = 地形 + 500）', () => {
    const spy = vi.spyOn(WallGeometry, 'createGeometry');
    try {
      const collection = new EntityCollection();
      collection.add(
        new Entity({
          wall: {
            positions: [equator(0), equator(0.01), equator(0.02)],
            maximumHeights: 500,
            heightReference: 'clampToGround',
            sampleHeight: () => 200,
            color: RED,
          },
        })
      );
      const { visualizer, live } = makeVisualizer(collection);
      expect(live()).toHaveLength(1);
      expect(spy).toHaveBeenCalled();

      const spyCall = spy.mock.calls[spy.mock.calls.length - 1];
      const options = spyCall[0];
      expect(options.positions).toHaveLength(3);
      expect(options.minimumHeights).toEqual([200, 200, 200]);
      expect(options.maximumHeights).toEqual([700, 700, 700]);
      visualizer.update(0.1);
    } finally {
      spy.mockRestore();
    }
  });

  it('采样回调抛错 → 退回非贴地高度（不中断渲染）且只警告一次', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const spy = vi.spyOn(WallGeometry, 'createGeometry');
    try {
      const collection = new EntityCollection();
      collection.add(
        new Entity({
          wall: {
            positions: [equator(0), equator(0.01)],
            maximumHeights: 500,
            heightReference: 'clampToGround',
            sampleHeight: () => {
              throw new Error('terrain sampler exploded');
            },
            color: RED,
          },
        })
      );
      const { visualizer, live } = makeVisualizer(collection);
      expect(live()).toHaveLength(1);
      const options = spy.mock.calls[spy.mock.calls.length - 1][0];
      expect(options.minimumHeights).toBeUndefined();
      expect(options.maximumHeights).toBe(500);
      expect(warn).toHaveBeenCalled();
    } finally {
      spy.mockRestore();
      warn.mockRestore();
    }
  });
});

describe('⑤ 坏属性类型与兼容字段', () => {
  it('坏字段不抛错、不建图元：wall 高度长度不匹配 / corridor 坏宽度 / rectangle 坏坐标 / 非数组', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const badWall = new Entity({
        wall: { positions: [equator(0), equator(0.01)], minimumHeights: [1], maximumHeights: 10, color: RED },
      });
      const badCorridor = new Entity({
        corridor: { positions: [equator(0), equator(0.01)], width: 'wide' as unknown as number, color: RED },
      });
      const badRectangle = new Entity({
        rectangle: {
          coordinates: { west: 0, south: Number.NaN, east: 0.1, north: 0.1 },
          color: RED,
        },
      });
      const nonArrayPositions = new Entity({
        wall: { positions: 'nope' as unknown as Cartesian3[], minimumHeights: 0, maximumHeights: 10 },
      });
      const collection = new EntityCollection();
      collection.add(badWall);
      collection.add(badCorridor);
      collection.add(badRectangle);
      collection.add(nonArrayPositions);
      const { visualizer, live } = makeVisualizer(collection);
      expect(() => visualizer.update(0.1)).not.toThrow();
      expect(live()).toHaveLength(0);
      // wall 的坏高度数组只警告一次
      const wallWarnings = warn.mock.calls.filter((args) => String(args[0]).includes('wall geometry could not be built'));
      expect(wallWarnings).toHaveLength(1);
      // 再次 update 不重复警告
      visualizer.update(0.2);
      expect(warn.mock.calls.filter((args) => String(args[0]).includes('wall geometry could not be built'))).toHaveLength(1);
    } finally {
      warn.mockRestore();
    }
  });

  it('rectangle.extrudedHeight：忽略并只警告一次；其余字段照常建图元', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const collection = new EntityCollection();
      const entity = new Entity({
        rectangle: {
          coordinates: { west: 0, south: 0, east: 0.01, north: 0.01 },
          extrudedHeight: 500,
          color: RED,
        },
      });
      collection.add(entity);
      const { visualizer, live } = makeVisualizer(collection);
      expect(live()).toHaveLength(1);
      const extrudedWarnings = warn.mock.calls.filter((args) => String(args[0]).includes('extrudedHeight'));
      expect(extrudedWarnings).toHaveLength(1);
      // 重建不重复警告
      entity.show = false;
      entity.show = true;
      expect(warn.mock.calls.filter((args) => String(args[0]).includes('extrudedHeight'))).toHaveLength(1);
      visualizer.update(0.1);
    } finally {
      warn.mockRestore();
    }
  });

  it('material 作为 color 的别名（wall / corridor / rectangle / ellipsoid / box）', () => {
    const collection = new EntityCollection();
    collection.add(new Entity({ wall: { positions: [equator(0), equator(0.01)], minimumHeights: 0, maximumHeights: 10, material: RED } }));
    collection.add(new Entity({ corridor: { positions: [equator(0), equator(0.01)], width: 10, material: RED } }));
    collection.add(new Entity({ rectangle: { coordinates: { west: 0, south: 0, east: 0.01, north: 0.01 }, material: RED } }));
    collection.add(new Entity({ position: new Cartesian3(1, 0, 0), ellipsoid: { radii: new Cartesian3(10, 10, 10), material: RED } }));
    collection.add(new Entity({ position: new Cartesian3(1, 0, 0), box: { dimensions: new Cartesian3(10, 10, 10), material: RED } }));
    const { visualizer, live } = makeVisualizer(collection);
    expect(live()).toHaveLength(5);
    for (const prim of live()) {
      expect(prim.color.red).toBe(1);
      expect(prim.color.green).toBe(0);
    }
    visualizer.update(0.1);
  });
});
