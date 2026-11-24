import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import type { Destination } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import { BoundingSphere } from '../../src/scene/BoundingSphere';

/**
 * Camera 目的地键名与数值防御回归闸门（2026-11-24）。
 *
 * 背景：`setView` / `flyTo` 的 `{ lon, lat, height }` 分支此前只认 `lon` / `lat`；
 * 47/56 页写成 `longitude` / `latitude` → 取到 undefined → 相机 NaN → 整屏黑，
 * 且编译器（内联脚本是纯 JS）与运行时都不报错。现在：
 *  - `longitude` / `latitude` 作为别名被接受；
 *  - lon / lat / height 缺失或非有限数 → 同步抛出带指引的错误。
 */

const EARTH = Camera.EARTH_SCALE;

/** 故意构造的非法目的地（TS 层不允许，模拟页面内联 JS 的运行时输入）。 */
const invalid = (value: unknown): Destination => value as Destination;

describe('Camera.resolveDestination 键名别名', () => {
  it('{lon, lat, height} 与 {longitude, latitude, height} 解析结果逐位相等', () => {
    const samples: Array<[number, number, number]> = [
      [116.4, 39.9, 400],       // 北京（47/56 页同类键名写错现场）
      [-75.2816, 40.0772, 20_000], // 负经度（20 页 KML）
      [131.4, 31.8, 30_000],    // 东海航迹（51 页）
      [0, 0, 0],                // 赤道本初子午线、贴地
      [-120.15, -31.45, 260_000], // 南半球
    ];
    for (const [lon, lat, height] of samples) {
      const short = Camera.resolveDestination({ lon, lat, height });
      const long = Camera.resolveDestination({ longitude: lon, latitude: lat, height });
      expect(long.x, `x @ ${lon},${lat}`).toBe(short.x);
      expect(long.y, `y @ ${lon},${lat}`).toBe(short.y);
      expect(long.z, `z @ ${lon},${lat}`).toBe(short.z);
    }
  });

  it('{longitude, latitude}（无 height）不抛错，height 默认 0（与显式 height: 0 逐位相等）', () => {
    const implicit = Camera.resolveDestination({ longitude: 1, latitude: 2 });
    const explicit = Camera.resolveDestination({ longitude: 1, latitude: 2, height: 0 });
    const short = Camera.resolveDestination({ lon: 1, lat: 2 });
    for (const p of [explicit, short]) {
      expect(p.x).toBe(implicit.x);
      expect(p.y).toBe(implicit.y);
      expect(p.z).toBe(implicit.z);
    }
    // height 0 → 落在地表：矢长 = 该纬度地表矢长
    expect(Cartesian3.magnitude(implicit)).toBeCloseTo(Camera.surfaceRadius(implicit), 12);
  });

  it('{x, y, z}（米制）分支结果不变：各分量除以 EARTH_SCALE', () => {
    const metres = Cartesian3.fromDegrees(116.4, 39.9, 400);
    const p = Camera.resolveDestination(metres);
    const scale = 1.0 / EARTH;
    expect(p.x).toBe(metres.x * scale);
    expect(p.y).toBe(metres.y * scale);
    expect(p.z).toBe(metres.z * scale);
    // 与「除以 EARTH_SCALE」在双精度末位内一致
    expect(p.x / (metres.x / EARTH)).toBeCloseTo(1, 15);
    expect(p.y / (metres.y / EARTH)).toBeCloseTo(1, 15);
    expect(p.z / (metres.z / EARTH)).toBeCloseTo(1, 15);
    // 入参不被改写
    expect(metres.x).toBe(Cartesian3.fromDegrees(116.4, 39.9, 400).x);
  });
});

describe('Camera.resolveDestination 非法目的地 → 显式抛错（不再 NaN 黑屏）', () => {
  /** [说明, 目的地]。TS 层构造不出的形状用 unknown 承载，模拟页面内联 JS 的运行时输入。 */
  const badDestinations: Array<[string, unknown]> = [
    ['空对象', {}],
    ['lon 为 NaN', { lon: NaN, lat: 0 }],
    ['缺 lat', { lon: 1 }],
    ['缺 lon（只写了 latitude 别名）', { latitude: 2, height: 10 }],
    ['height 为 NaN', { lon: 1, lat: 2, height: NaN }],
    ['lon 为 Infinity', { lon: Infinity, lat: 0 }],
    ['字符串数值（不再被隐式转成数字）', { longitude: '116.4', latitude: 39.9, height: 400 }],
    ['键名拼错 lng（47/56 页同族）', { lng: 116.4, lat: 39.9, height: 400 }],
  ];

  it.each(badDestinations)('%s → 抛出带指引的错误', (_label, bad) => {
    expect(() => Camera.resolveDestination(invalid(bad))).toThrow(/Camera destination/);
    expect(() => Camera.resolveDestination(invalid(bad)))
      .toThrow(/lon\/lat\/height must be finite numbers \(keys: lon, lat, height\)/);
  });

  it('错误信息带上原样目的地：NaN 不被 JSON 吞成 null，拼错的键名可见', () => {
    let message = '';
    try {
      Camera.resolveDestination(invalid({ lng: 116.4, lat: 39.9, height: 400 }));
    } catch (err) {
      message = (err as Error).message;
    }
    expect(message).toContain('"lng":116.4');
    expect(message).toContain('keys: lon, lat, height');

    try {
      Camera.resolveDestination(invalid({ lon: NaN, lat: 0 }));
    } catch (err) {
      message = (err as Error).message;
    }
    expect(message).toContain('"lon":"NaN"');
    expect(message).not.toContain('null');
  });

  it('不可序列化的目的地退化为 String()，不因序列化二次抛错', () => {
    const cyclic: Record<string, unknown> = { lat: 1 };
    cyclic.self = cyclic; // JSON.stringify 会抛 TypeError（循环引用）
    expect(() => Camera.resolveDestination(invalid(cyclic)))
      .toThrow(/lon\/lat\/height must be finite numbers/);
  });

  it('误传 Cartographic（弧度 / 归一化高度）→ 报错指路，而不是被别名当成「度」', () => {
    // Cartographic 结构上带 longitude/latitude/height，TS 视为合法别名目的地——
    // 只能在运行时拦截。
    const carto = Cartographic.fromDegrees(116.4, 39.9, 400 / EARTH);
    expect(() => Camera.resolveDestination(carto)).toThrow(/Cartographic is radians/);
  });
});

describe('错误沿 setView / flyTo / flyToBoundingSphere 调用链冒泡', () => {
  it('setView：别名键名正常定位，非法键名同步抛出且不改写相机位置', () => {
    const camera = new Camera();
    camera.setView({ destination: { longitude: 116.4, latitude: 39.9, height: 30_000 } });
    const viaAlias = camera.position.clone();
    camera.setView({ destination: { lon: 116.4, lat: 39.9, height: 30_000 } });
    expect(camera.position.x).toBe(viaAlias.x);
    expect(camera.position.y).toBe(viaAlias.y);
    expect(camera.position.z).toBe(viaAlias.z);

    const before = camera.position.clone();
    expect(() => camera.setView({ destination: invalid({ lng: 1, lat: 2, height: 3 }) }))
      .toThrow(/Camera destination/);
    expect(camera.position.x).toBe(before.x);
    expect(camera.position.y).toBe(before.y);
    expect(camera.position.z).toBe(before.z);
  });

  it('flyTo：非法目的地同步抛出，且不留下半截飞行', () => {
    const camera = new Camera();
    camera.setView({ destination: { lon: 116.4, lat: 39.9, height: 30_000 } });
    expect(() => camera.flyTo({ destination: invalid({ longitude: 116.4 }) }))
      .toThrow(/lon\/lat\/height must be finite numbers/);
    expect(camera.inFlight).toBe(false);
    camera.flyTo({ destination: { longitude: 2.2945, latitude: 48.8583, height: 2500 }, duration: 1 });
    expect(camera.inFlight).toBe(true);
  });

  it('flyToBoundingSphere：走 Cartesian3 分支，不受影响', () => {
    const camera = new Camera();
    camera.setView({ destination: { lon: 10, lat: 10, height: 20_000_000 } });
    expect(() => camera.flyToBoundingSphere(new BoundingSphere(new Cartesian3(1, 0, 0), 1000), {
      duration: 2,
    })).not.toThrow();
    expect(camera.inFlight).toBe(true);
  });
});
