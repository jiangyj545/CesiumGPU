import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { Camera } from '../../src/scene/Camera';
import { CesiumMath } from '../../src/math/CesiumMath';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import {
  COMPASS16,
  CompassWidget,
  CompassBarWidget,
  ScaleBarWidget,
  LocationBarWidget,
  ZoomControllerWidget,
  LoadingMaskWidget,
  TooltipWidget,
  LayerSwipeWidget,
  HawkEyeWidget,
  TourRecorderWidget,
  EARTH_RADIUS_M,
  cameraPoseOf,
  ecefToLonLatHeight,
  extractGeoJsonRings,
  formatHeight,
  formatLonLat,
  formatScaleBar,
  geodeticEastNorthUp,
  groundResolutionM,
  headingToCompass16,
  interpolateCameraPath,
  mouseToLonLat,
  mouseToNdc,
  niceGridStepDeg,
  normalizeLon,
  orthoProject,
  parseTour,
  serializeTour,
  viewFootprint,
  SCALE_BAR_TARGET_PX,
  type CameraPose,
} from '../../src/ui/WidgetsExt';

// ── 最小 DOM 桩：记录 on* 属性处理器，可手动派发事件；canvas.getContext 返回 null ──

type Handler = (ev: Record<string, unknown>) => unknown;

interface FakeElement {
  tagName: string;
  className: string;
  style: Record<string, string>;
  textContent: string;
  title: string;
  type: string;
  value: string;
  id: string;
  children: FakeElement[];
  parentNode: FakeElement | null;
  clientWidth: number;
  clientHeight: number;
  offsetWidth: number;
  offsetHeight: number;
  width: number;
  height: number;
  rect: { left: number; top: number; width: number; height: number };
  classList: { add(...c: string[]): void; remove(...c: string[]): void; contains(c: string): boolean };
  appendChild<T extends FakeElement>(child: T): T;
  append(...children: FakeElement[]): void;
  remove(): void;
  setAttribute(k: string, v: string): void;
  getBoundingClientRect(): { left: number; top: number; width: number; height: number };
  getContext(type: string): null;
  setPointerCapture(pointerId: number): void;
  captured: number[];
  fire(type: string, ev?: Record<string, unknown>): void;
  handler(type: string): Handler | undefined;
}

function camelize(name: string): string {
  return name.replace(/-([a-z])/g, (_m, c: string) => c.toUpperCase());
}

function hyphenate(name: string): string {
  return name.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`);
}

/** 近似 CSSStyleDeclaration：cssText 赋值会解析成单个属性，读取 cssText 重新序列化。 */
function makeStyle(): Record<string, string> {
  const props: Record<string, string> = {};
  return new Proxy(props, {
    set(target, key, value) {
      if (key === 'cssText') {
        for (const k of Object.keys(target)) delete target[k];
        for (const decl of String(value).split(';')) {
          const i = decl.indexOf(':');
          if (i < 0) continue;
          target[camelize(decl.slice(0, i).trim())] = decl.slice(i + 1).trim();
        }
        return true;
      }
      target[key as string] = String(value);
      return true;
    },
    get(target, key) {
      if (key === 'cssText') {
        return Object.entries(target).map(([k, v]) => `${hyphenate(k)}:${v}`).join(';');
      }
      return target[key as string];
    },
  });
}

function makeElement(tag: string): FakeElement {
  const classes = new Set<string>();
  const el: FakeElement = {
    tagName: tag.toUpperCase(),
    className: '',
    style: makeStyle(),
    textContent: '',
    title: '',
    type: '',
    value: '',
    id: '',
    children: [],
    parentNode: null,
    clientWidth: 800,
    clientHeight: 600,
    offsetWidth: 160,
    offsetHeight: 22,
    width: 0,
    height: 0,
    rect: { left: 0, top: 0, width: 800, height: 600 },
    classList: {
      add: (...c: string[]) => { for (const x of c) classes.add(x); },
      remove: (...c: string[]) => { for (const x of c) classes.delete(x); },
      contains: (c: string) => classes.has(c),
    },
    appendChild(child) {
      child.parentNode = el;
      el.children.push(child);
      return child;
    },
    append(...children) {
      for (const c of children) el.appendChild(c);
    },
    remove() {
      if (el.parentNode) {
        const i = el.parentNode.children.indexOf(el);
        if (i >= 0) el.parentNode.children.splice(i, 1);
        el.parentNode = null;
      }
    },
    setAttribute(k, v) {
      if (k === 'id') el.id = v;
    },
    getBoundingClientRect() {
      return el.rect;
    },
    getContext() {
      return null;
    },
    setPointerCapture(pointerId) {
      el.captured.push(pointerId);
    },
    captured: [],
    fire(type, ev = {}) {
      const h = el.handler(type);
      if (h) h({ type, preventDefault() {}, pointerId: 1, clientX: 0, clientY: 0, ...ev });
    },
    handler(type) {
      const h = (el as unknown as Record<string, unknown>)[`on${type}`];
      return typeof h === 'function' ? (h as Handler) : undefined;
    },
  };
  return el;
}

function installDom(): { container: FakeElement; doc: Record<string, unknown> } {
  const body = makeElement('body');
  const head = makeElement('head');
  const doc = {
    createElement: (tag: string) => makeElement(tag),
    head,
    body,
    getElementById: () => null,
  };
  vi.stubGlobal('document', doc);
  const container = makeElement('div');
  body.appendChild(container);
  return { container, doc };
}

function closeTo(actual: number, expected: number, digits = 9): void {
  expect(Math.abs(actual - expected)).toBeLessThan(Math.pow(10, -digits));
}

/** 真实引擎相机：武汉上空 50 km，给定三轴角。 */
function makeCamera(heading = 0, pitch = -CesiumMath.PI_OVER_TWO, roll = 0): Camera {
  const cam = new Camera();
  cam.setAspectRatio(800 / 600);
  cam.setView({ destination: { lon: 114.3, lat: 30.5, height: 50000 }, orientation: { heading, pitch, roll } });
  return cam;
}

describe('WidgetsExt 纯函数：刻度 / 方位 / 分辨率', () => {
  it('formatScaleBar 自动选 1/2/5×10ⁿ 整数刻度并换算 km', () => {
    expect(formatScaleBar(999)).toEqual({ meters: 500, unit: 'm', label: '500 m', minorM: 100 });
    expect(formatScaleBar(110).label).toBe('100 m');
    expect(formatScaleBar(2.0).label).toBe('2 m');
    expect(formatScaleBar(0.3).label).toBe('0.2 m');
    expect(formatScaleBar(1500)).toEqual({ meters: 1000, unit: 'km', label: '1 km', minorM: 500 });
    expect(formatScaleBar(2500).label).toBe('2 km');
    expect(formatScaleBar(25000).label).toBe('20 km');
    expect(formatScaleBar(1e7).label).toBe('10000 km');
    // 刻度恒 ≤ 目标，且 ≥ 目标的 40%（最差：目标略小于 5×10ⁿ → 2×10ⁿ）
    for (const target of [3, 7, 11, 49, 123, 777, 4321, 99999]) {
      const spec = formatScaleBar(target);
      expect(spec.meters).toBeLessThanOrEqual(target);
      expect(spec.meters).toBeGreaterThan(target / 2.5);
    }
  });

  it('formatScaleBar 对 0 / 负数 / NaN 抛 RangeError', () => {
    expect(() => formatScaleBar(0)).toThrow(RangeError);
    expect(() => formatScaleBar(-5)).toThrow(RangeError);
    expect(() => formatScaleBar(Number.NaN)).toThrow(RangeError);
    expect(() => formatScaleBar(Number.POSITIVE_INFINITY)).toThrow(RangeError);
  });

  it('headingToCompass16 覆盖 16 方位、负角度与 360 环绕', () => {
    expect(COMPASS16.length).toBe(16);
    expect(headingToCompass16(0)).toBe('N');
    expect(headingToCompass16(22.5)).toBe('NNE');
    expect(headingToCompass16(45)).toBe('NE');
    expect(headingToCompass16(90)).toBe('E');
    expect(headingToCompass16(180)).toBe('S');
    expect(headingToCompass16(270)).toBe('W');
    expect(headingToCompass16(11.25)).toBe('NNE'); // 正中取顺时针侧
    expect(headingToCompass16(350)).toBe('N');
    expect(headingToCompass16(359.9)).toBe('N');
    expect(headingToCompass16(-90)).toBe('W');
    expect(headingToCompass16(725)).toBe('N'); // 725° ≡ 5°
    expect(() => headingToCompass16(Number.NaN)).toThrow(RangeError);
  });

  it('groundResolutionM = 2·h·tan(fovy/2)/H，高度下限 1 m，非法视口抛错', () => {
    closeTo(groundResolutionM(1000, CesiumMath.PI_OVER_TWO, 1000), 2, 12);
    closeTo(groundResolutionM(50000, CesiumMath.toRadians(35), 1080), (2 * 50000 * Math.tan(CesiumMath.toRadians(17.5))) / 1080);
    closeTo(groundResolutionM(-5, CesiumMath.PI_OVER_TWO, 1000), 0.002);
    expect(() => groundResolutionM(10, 1, 0)).toThrow(RangeError);
    expect(() => groundResolutionM(Number.NaN, 1, 100)).toThrow(RangeError);
  });

  it('formatLonLat / formatHeight / normalizeLon', () => {
    expect(formatLonLat(114.3, 30.5)).toBe('114.3000°E 30.5000°N');
    expect(formatLonLat(-114.3, -30.5)).toBe('114.3000°W 30.5000°S');
    expect(formatLonLat(190, 10)).toBe('170.0000°W 10.0000°N');
    expect(normalizeLon(181)).toBe(-179);
    expect(normalizeLon(-181)).toBe(179);
    expect(() => formatLonLat(Number.NaN, 0)).toThrow(RangeError);
    expect(formatHeight(456)).toBe('456 m');
    expect(formatHeight(50000)).toBe('50.0 km');
    expect(formatHeight(-12345)).toBe('-12.3 km');
    expect(formatHeight(Number.NaN)).toBe('—');
  });

  it('niceGridStepDeg 取 ≥ 下限的最小候选间距', () => {
    expect(niceGridStepDeg(0.1)).toBe(0.25);
    expect(niceGridStepDeg(0.2)).toBe(0.25);
    expect(niceGridStepDeg(0.4)).toBe(0.5);
    expect(niceGridStepDeg(1)).toBe(1);
    expect(niceGridStepDeg(7)).toBe(10);
    expect(niceGridStepDeg(20)).toBe(30);
    expect(niceGridStepDeg(100)).toBe(90);
    expect(niceGridStepDeg(Number.NaN)).toBe(0.25);
  });
});

describe('WidgetsExt 纯函数：相机位姿 / 鼠标拾取 / 路径插值', () => {
  it('cameraPoseOf 与引擎 Camera.setView 三轴角精确往返、经纬高 = 引擎真椭球逆解', () => {
    const cam = makeCamera(1.2, -0.6, 0.1);
    const pose = cameraPoseOf(cam);
    // setView({lon,lat,height}) 是径向缩放，相机实际大地纬度略偏离 30.5（已知约定）——以引擎逆解为准
    const geo = Cartographic.fromCartesian(
      Cartesian3.multiplyByScalar(cam.position, EARTH_RADIUS_M, new Cartesian3()),
    );
    closeTo(pose.lon, CesiumMath.toDegrees(geo.longitude), 12);
    closeTo(pose.lat, CesiumMath.toDegrees(geo.latitude), 12);
    closeTo(pose.height, geo.height * EARTH_RADIUS_M, 6);
    closeTo(pose.lat, 30.5, 2);
    closeTo(pose.height / 50000, 1, 3); // 径向缩放：真大地高与请求值差 ≈ h·8.6e-4（已知约定）
    closeTo(pose.heading, 1.2, 9);
    closeTo(pose.pitch, -0.6, 9);
    closeTo(pose.roll, 0.1, 9);
    // 用 fromDegrees 回放同一经纬高 → 位置与原位置一致（录制 / 双画布同步都走这条链）
    const cam2 = new Camera();
    cam2.setView({ destination: Cartesian3.fromDegrees(pose.lon, pose.lat, pose.height), orientation: pose });
    expect(Cartesian3.distance(cam.position, cam2.position)).toBeLessThan(1e-6);
    expect(Cartesian3.distance(cam.direction, cam2.direction)).toBeLessThan(1e-12);
  });

  it('天底视角（pitch = −90°）航向由屏幕上方给出、滚转归零', () => {
    const cam = makeCamera(2.0, -CesiumMath.PI_OVER_TWO, 0);
    const pose = cameraPoseOf(cam);
    closeTo(pose.pitch, -CesiumMath.PI_OVER_TWO, 9);
    closeTo(pose.heading, 2.0, 9);
    expect(Math.abs(pose.roll)).toBeLessThan(1e-9);
  });

  it('ecefToLonLatHeight / geodeticEastNorthUp 基本正确', () => {
    const p = geodeticEastNorthUp({ x: 1, y: 0, z: 0 });
    closeTo(p.east.x, 0, 12);
    closeTo(p.east.y, 1, 12);
    closeTo(p.east.z, 0, 12);
    closeTo(p.up.x, 1, 12);
    closeTo(p.north.z, 1, 12);
    const geo = ecefToLonLatHeight({ x: 1, y: 0, z: 0 });
    closeTo(geo.lon, 0, 12);
    closeTo(geo.lat, 0, 12);
    closeTo(geo.height, 0, 6);
  });

  it('mouseToNdc 左上 = (−1, 1)、右下 = (1, −1)，非法尺寸抛错', () => {
    expect(mouseToNdc(0, 0, 100, 100)).toEqual({ x: -1, y: 1 });
    expect(mouseToNdc(100, 100, 100, 100)).toEqual({ x: 1, y: -1 });
    expect(mouseToNdc(50, 50, 100, 100)).toEqual({ x: 0, y: 0 });
    expect(() => mouseToNdc(0, 0, 0, 100)).toThrow(RangeError);
  });

  it('mouseToLonLat 屏幕中心命中星下点，画布外角落仍落在地球上', () => {
    const cam = makeCamera();
    const camPose = cameraPoseOf(cam);
    const centre = mouseToLonLat(cam, 400, 300, 800, 600);
    expect(centre).not.toBeNull();
    closeTo(centre!.lon, camPose.lon, 3);
    closeTo(centre!.lat, camPose.lat, 3);
    expect(Math.abs(centre!.height)).toBeLessThan(1);
    const corner = mouseToLonLat(cam, 0, 0, 800, 600);
    expect(corner).not.toBeNull();
    // 北朝上：左上角 = 西北
    expect(corner!.lon).toBeLessThan(camPose.lon);
    expect(corner!.lat).toBeGreaterThan(camPose.lat);
  });

  it('viewFootprint 沿屏幕外框采样 4·n 个点且全部落在视域附近', () => {
    const cam = makeCamera();
    const pts = viewFootprint(cam, 6);
    expect(pts.length).toBe(24);
    for (const p of pts) {
      expect(p.lon).toBeGreaterThan(113.5);
      expect(p.lon).toBeLessThan(115.1);
      expect(p.lat).toBeGreaterThan(29.9);
      expect(p.lat).toBeLessThan(31.1);
    }
    const spanLon = Math.max(...pts.map((p) => p.lon)) - Math.min(...pts.map((p) => p.lon));
    expect(spanLon).toBeGreaterThan(0.2);
    expect(spanLon).toBeLessThan(1);
  });

  it('interpolateCameraPath 端点钳制、中点线性、单帧、空序列', () => {
    const poses: CameraPose[] = [
      { t: 0, lon: 114, lat: 30, height: 1000, heading: 0, pitch: -1, roll: 0 },
      { t: 10, lon: 114.5, lat: 31, height: 3000, heading: 1, pitch: -0.5, roll: 0.2 },
    ];
    expect(interpolateCameraPath([], 5)).toBeNull();
    const before = interpolateCameraPath(poses, -3)!;
    expect(before.t).toBe(0);
    expect(before.lon).toBe(114);
    const after = interpolateCameraPath(poses, 99)!;
    expect(after.t).toBe(10);
    expect(after.height).toBe(3000);
    const mid = interpolateCameraPath(poses, 5)!;
    expect(mid.t).toBe(5);
    closeTo(mid.lon, 114.25, 12);
    closeTo(mid.lat, 30.5, 12);
    closeTo(mid.height, 2000, 9);
    closeTo(mid.heading, 0.5, 12);
    closeTo(mid.pitch, -0.75, 12);
    closeTo(mid.roll, 0.1, 12);
    const single = interpolateCameraPath([poses[0]], 42)!;
    expect(single.t).toBe(0); // 单帧：t 钳到该帧
    expect(single.lon).toBe(114);
    expect(() => interpolateCameraPath(poses, Number.NaN)).toThrow(RangeError);
  });

  it('interpolateCameraPath 航向跨 0° 与经度跨 180° 经线都走短弧', () => {
    const d = CesiumMath.DEGREES_PER_RADIAN;
    const poses: CameraPose[] = [
      { t: 0, lon: 179, lat: 0, height: 100, heading: CesiumMath.toRadians(350), pitch: -1, roll: 0 },
      { t: 1, lon: -179, lat: 0, height: 100, heading: CesiumMath.toRadians(10), pitch: -1, roll: 0 },
    ];
    const mid = interpolateCameraPath(poses, 0.5)!;
    expect(Math.abs(mid.lon)).toBe(180);
    closeTo(mid.heading * d, 0, 9);
    const q = interpolateCameraPath(poses, 0.25)!;
    closeTo(q.lon, 179.5, 9);
    closeTo(q.heading * d, -5, 9); // 航向输出归到 (−π, π]：355° ≡ −5°
  });

  it('serializeTour / parseTour 往返，非法输入抛错', () => {
    const poses: CameraPose[] = [
      { t: 0, lon: 114, lat: 30, height: 1000, heading: 0, pitch: -1, roll: 0 },
      { t: 2, lon: 115, lat: 31, height: 2000, heading: 0.5, pitch: -0.5, roll: 0 },
    ];
    expect(parseTour(serializeTour(poses))).toEqual(poses);
    expect(() => parseTour('{')).toThrow(/invalid JSON/);
    expect(() => parseTour('{"version":1}')).toThrow(/poses/);
    expect(() => parseTour('{"poses":[{"t":0,"lon":"x"}]}')).toThrow(/"lon"/);
    expect(() => parseTour(JSON.stringify({ poses: [poses[1], poses[0]] }))).toThrow(/non-decreasing/);
  });

  it('orthoProject：中心可见、东侧 x 正、背面不可见', () => {
    const frame = geodeticEastNorthUp({ x: 6378137, y: 0, z: 0 });
    const c = orthoProject({ lon: 0, lat: 0 }, frame);
    expect(c.visible).toBe(true);
    closeTo(c.z, 1, 12);
    const e = orthoProject({ lon: 10, lat: 0 }, frame);
    expect(e.visible).toBe(true);
    closeTo(e.x, Math.sin(CesiumMath.toRadians(10)), 12);
    closeTo(e.y, 0, 12);
    const n = orthoProject({ lon: 0, lat: 10 }, frame);
    closeTo(n.y, Math.sin(CesiumMath.toRadians(10)), 12);
    expect(orthoProject({ lon: 180, lat: 0 }, frame).visible).toBe(false);
  });

  it('extractGeoJsonRings：Polygon / MultiPolygon / 坏坐标，以及仓库 china.geojson 真数据', () => {
    const tiny = {
      type: 'FeatureCollection',
      features: [
        { type: 'Feature', geometry: { type: 'Polygon', coordinates: [[[0, 0], [1, 0], [1, 1], [0, 0]], [[0.2, 0.2], [0.3, 0.2], [0.3, 0.3]]] } },
        { type: 'Feature', geometry: { type: 'MultiPolygon', coordinates: [[[[10, 10], [11, 10], [11, 11]]]] } },
        { type: 'Feature', geometry: { type: 'Point', coordinates: [5, 5] } },
      ],
    };
    const rings = extractGeoJsonRings(tiny);
    expect(rings.length).toBe(3);
    expect(rings[0].length).toBe(4);
    expect(rings[1].length).toBe(3);
    expect(rings[2]).toEqual([{ lon: 10, lat: 10 }, { lon: 11, lat: 10 }, { lon: 11, lat: 11 }]);
    expect(extractGeoJsonRings({ type: 'Polygon', coordinates: [[['a', 0], [1, 1], [2]]] }).length).toBe(0);
    expect(extractGeoJsonRings(null)).toEqual([]);

    const file = resolve(process.cwd(), 'public/data/china.geojson');
    const china = extractGeoJsonRings(JSON.parse(readFileSync(file, 'utf8')));
    expect(china.length).toBeGreaterThan(0);
    const vertices = china.reduce((n, r) => n + r.length, 0);
    expect(vertices).toBeGreaterThan(1000);
    for (const ring of china) {
      for (const p of ring) {
        expect(p.lon).toBeGreaterThan(70);
        expect(p.lon).toBeLessThan(140);
        expect(p.lat).toBeGreaterThan(0);
        expect(p.lat).toBeLessThan(55);
      }
    }
  });
});

describe('WidgetsExt 控件（Node 无 DOM 环境）', () => {
  let container: FakeElement;

  beforeEach(() => {
    container = installDom().container;
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('9 个控件 mount 都返回带预期 class 的元素并挂到容器，destroy 后移除', () => {
    const widgets = [
      new CompassWidget(), new CompassBarWidget(), new ScaleBarWidget(), new LocationBarWidget(),
      new ZoomControllerWidget(), new LoadingMaskWidget(), new TooltipWidget(), new LayerSwipeWidget(),
      new HawkEyeWidget(), new TourRecorderWidget(),
    ];
    const expected = [
      'cg-widget-compass', 'cg-widget-compass-bar', 'cg-widget-scale-bar', 'cg-widget-location-bar',
      'cg-widget-zoom', 'cg-widget-loading-mask', 'cg-widget-tooltip', 'cg-widget-swipe',
      'cg-widget-hawk-eye', 'cg-widget-tour',
    ];
    const els = widgets.map((w) => w.mount(container as unknown as HTMLElement));
    expect(els.map((e) => e.className)).toEqual(expected);
    expect(container.children.length).toBe(widgets.length);
    expect(els.every((e) => e.style.cssText.length > 0)).toBe(true);
    for (const w of widgets) w.destroy();
    expect(container.children.length).toBe(0);
  });

  it('CompassWidget：指针随航向反转、标签度数 + 方位、点击回正北', () => {
    const w = new CompassWidget();
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    const needle = el.children.find((c) => c.className === 'cg-widget-compass-needle')!;
    const label = el.children.find((c) => c.className === 'cg-widget-compass-label')!;
    expect(label.textContent).toBe('000° N');
    w.update(CesiumMath.PI_OVER_FOUR);
    expect(needle.style.transform).toBe('rotate(-45.00deg)');
    expect(label.textContent).toBe('045° NE');
    w.update(CesiumMath.toRadians(270));
    expect(w.headingDeg).toBe(270);
    expect(label.textContent).toBe('270° W');
    expect(w.element).toBe(el);

    const cam = makeCamera(CesiumMath.PI_OVER_TWO, -0.5, 0);
    w.bind(cam);
    el.fire('click');
    const pose = cameraPoseOf(cam);
    closeTo(pose.heading, 0, 9);
    closeTo(pose.pitch, -0.5, 9);
    closeTo(pose.lon, 114.3, 9);
    w.destroy();
    expect(w.element).toBeNull();
  });

  it('CompassBarWidget：读数随航向更新，无 2D 上下文也不抛错', () => {
    const w = new CompassBarWidget();
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    const readout = el.children.find((c) => c.className === 'cg-widget-compass-bar-readout')!;
    expect(w.isDrawable).toBe(false);
    expect(readout.textContent).toBe('000° N');
    expect(() => w.update(CesiumMath.PI_OVER_TWO)).not.toThrow();
    expect(w.headingDeg).toBe(90);
    expect(readout.textContent).toBe('090° E');
    w.update(CesiumMath.toRadians(-45));
    expect(w.headingDeg).toBe(315);
    expect(readout.textContent).toBe('315° NW');
  });

  it('ScaleBarWidget：按分辨率选整数刻度并换算像素宽度，非法分辨率隐藏', () => {
    const w = new ScaleBarWidget();
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    const bar = el.children.find((c) => c.className === 'cg-widget-scale-bar-bar')!;
    const label = el.children.find((c) => c.className === 'cg-widget-scale-bar-label')!;
    w.update(1);
    expect(w.spec?.label).toBe('100 m');
    expect(bar.style.width).toBe('100.0px');
    expect(label.textContent).toBe('100 m');
    w.update(25);
    // 25 m/px × 110 px = 2750 m → 2000 m → 80 px
    expect(w.spec?.meters).toBe(2000);
    expect(w.barPx).toBe(80);
    expect(label.textContent).toBe('2 km');
    expect(w.resolution).toBe(25);
    expect(SCALE_BAR_TARGET_PX).toBe(110);
    w.update(Number.NaN);
    expect(w.spec).toBeNull();
    expect(bar.style.display).toBe('none');
    expect(label.textContent).toBe('—');
  });

  it('LocationBarWidget：mousemove 拾取经纬高、update 渲染三段、mouseleave 清空', () => {
    const w = new LocationBarWidget();
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    const mouse = el.children.find((c) => c.className === 'cg-widget-location-bar-mouse')!;
    const camSeg = el.children.find((c) => c.className === 'cg-widget-location-bar-camera')!;
    const fps = el.children.find((c) => c.className === 'cg-widget-location-bar-fps')!;
    const canvas = makeElement('canvas');
    canvas.rect = { left: 100, top: 50, width: 800, height: 600 };
    const cam = makeCamera();
    w.bind(canvas as unknown as HTMLCanvasElement, cam);
    canvas.fire('mousemove', { clientX: 500, clientY: 350 });
    expect(w.mouse).not.toBeNull();
    const camPose = cameraPoseOf(cam);
    closeTo(w.mouse!.lon, camPose.lon, 3);
    closeTo(w.mouse!.lat, camPose.lat, 3);
    w.update({ cameraHeightM: 50000, pitchRad: -CesiumMath.PI_OVER_TWO, fps: 60 });
    expect(mouse.textContent).toMatch(/^鼠标 114\.30\d+°E 30\.4\d+°N 高程 0 m$/);
    expect(camSeg.textContent).toBe('相机高度 50.0 km · 俯仰 -90°');
    expect(fps.textContent).toBe('60 FPS');
    canvas.fire('mouseleave');
    w.update({ cameraHeightM: null, fps: null });
    expect(mouse.textContent).toBe('鼠标 —');
    expect(camSeg.textContent).toBe('相机高度 —');
    expect(fps.textContent).toBe('— FPS');
    w.setMouse({ lon: 1, lat: 2, height: 3 });
    w.update({ cameraHeightM: 5 });
    expect(mouse.textContent).toBe('鼠标 1.0000°E 2.0000°N 高程 3 m');
  });

  it('ZoomControllerWidget：+ / − / 主页 回调；bind 后 + = zoom(−ln2)、主页 flyTo 回初始位姿', () => {
    const w = new ZoomControllerWidget();
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    const zoomCalls: number[] = [];
    let homeCalls = 0;
    w.onZoom = (d) => zoomCalls.push(d);
    w.onHome = () => { homeCalls++; };
    el.children[0].fire('click');
    el.children[1].fire('click');
    el.children[2].fire('click');
    expect(zoomCalls).toEqual([1, -1]);
    expect(homeCalls).toBe(1);

    const cam = makeCamera(0.3, -0.4, 0);
    const realZoom = cam.zoom.bind(cam);
    const deltas: number[] = [];
    cam.zoom = (d: number) => { deltas.push(d); realZoom(d); };
    const flew: unknown[] = [];
    const realFly = cam.flyTo.bind(cam);
    cam.flyTo = (o) => { flew.push(o); realFly(o); };
    const home = cameraPoseOf(cam);
    w.bind(cam);
    el.children[0].fire('click');
    el.children[1].fire('click');
    closeTo(deltas[0], -Math.LN2, 12);
    closeTo(deltas[1], Math.LN2, 12);
    cam.setView({ destination: { lon: 100, lat: 20, height: 1000000 } });
    el.children[2].fire('click');
    expect(flew.length).toBe(1);
    expect(cam.inFlight).toBe(true);
    for (let i = 0; i < 400; i++) cam.updateFlight(1 / 60);
    const back = cameraPoseOf(cam);
    closeTo(back.lon, home.lon, 6);
    closeTo(back.lat, home.lat, 6);
    closeTo(back.height, home.height, 3);
  });

  it('LoadingMaskWidget 状态机：初始隐藏 → show(msg, p) 可见 → setProgress → hide', () => {
    const w = new LoadingMaskWidget();
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    const box = el.children[0];
    const msg = box.children.find((c) => c.className === 'cg-widget-loading-msg')!;
    const track = box.children.find((c) => c.className === 'cg-widget-loading-track')!;
    const fill = track.children[0];
    expect(w.visible).toBe(false);
    expect(el.style.display).toBe('none');
    w.show('正在加载影像…', 0.5);
    expect(w.visible).toBe(true);
    expect(el.style.display).toBe('flex');
    expect(w.message).toBe('正在加载影像…');
    expect(msg.textContent).toBe('正在加载影像…');
    expect(w.progress).toBe(0.5);
    expect(fill.style.width).toBe('50.0%');
    w.setProgress(1.7);
    expect(fill.style.width).toBe('100.0%');
    w.setProgress(null);
    expect(w.progress).toBeNull();
    expect(fill.style.width).toBe('100%');
    w.hide();
    expect(w.visible).toBe(false);
    expect(el.style.display).toBe('none');
    w.show();
    expect(w.message).toBe('加载中…');
    expect(w.visible).toBe(true);
  });

  it('TooltipWidget：bind 后悬停显示、移动跟随并防溢出、离开隐藏、解绑失效', () => {
    const vp = { width: 1280, height: 720 };
    const w = new TooltipWidget({ viewport: () => vp });
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    const btn = makeElement('button');
    const unbind = w.bind(btn as unknown as HTMLElement, () => '动态提示');
    expect(w.visible).toBe(false);
    expect(el.style.display).toBe('none');
    btn.fire('mouseenter');
    expect(w.visible).toBe(true);
    expect(w.text).toBe('动态提示');
    expect(el.textContent).toBe('动态提示');
    btn.fire('mousemove', { clientX: 100, clientY: 50 });
    expect(el.style.left).toBe('114px');
    expect(el.style.top).toBe('68px');
    btn.fire('mousemove', { clientX: 1270, clientY: 715 });
    expect(el.style.left).toBe('1116px');
    expect(el.style.top).toBe('694px');
    btn.fire('mouseleave');
    expect(w.visible).toBe(false);
    expect(el.style.display).toBe('none');
    unbind();
    btn.fire('mouseenter');
    expect(w.visible).toBe(false);
    w.show('静态', 10, 10);
    expect(w.visible).toBe(true);
    expect(el.style.left).toBe('24px');
  });

  it('LayerSwipeWidget：默认隐藏、setEnabled 显示、setRatio 同步分割线并回调、applyClip、拖动', () => {
    const w = new LayerSwipeWidget();
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    const line = el.children.find((c) => c.className === 'cg-widget-swipe-line')!;
    const handle = el.children.find((c) => c.className === 'cg-widget-swipe-handle')!;
    expect(w.enabled).toBe(false);
    expect(el.style.display).toBe('none');
    expect(line.style.left).toBe('50.000%');
    const toggles: boolean[] = [];
    const ratios: number[] = [];
    w.onToggle = (v) => toggles.push(v);
    w.onRatioChange = (r) => ratios.push(r);
    w.setEnabled(true);
    expect(el.style.display).toBe('block');
    expect(toggles).toEqual([true]);
    w.setRatio(0.3);
    expect(line.style.left).toBe('30.000%');
    expect(handle.style.left).toBe('30.000%');
    expect(ratios).toEqual([0.3]);
    w.setRatio(1.4);
    expect(w.ratio).toBe(1);
    expect(() => w.setRatio(Number.NaN)).toThrow(RangeError);

    const target = makeElement('div');
    LayerSwipeWidget.applyClip(target as unknown as HTMLElement, 0.25);
    expect(target.style.clipPath).toBe('inset(0 0 0 25.000%)');
    LayerSwipeWidget.applyClip(target as unknown as HTMLElement, null);
    expect(target.style.clipPath).toBe('none');
    w.setLabels('影像 A', '影像 B');
    const chips = el.children.filter((c) => c.className.indexOf('cg-widget-swipe-chip') === 0);
    expect(chips.map((c) => c.textContent)).toEqual(['影像 A', '影像 B']);

    el.rect = { left: 0, top: 0, width: 800, height: 600 };
    handle.fire('pointerdown', { clientX: 400, pointerId: 7 });
    expect(w.dragging).toBe(true);
    expect(handle.captured).toEqual([7]);
    handle.fire('pointermove', { clientX: 200 });
    expect(w.ratio).toBe(0.25);
    expect(line.style.left).toBe('25.000%');
    line.fire('pointermove', { clientX: 760 });
    expect(w.ratio).toBeCloseTo(0.95, 12);
    handle.fire('pointerup');
    expect(w.dragging).toBe(false);
    handle.fire('pointermove', { clientX: 100 });
    expect(w.ratio).toBeCloseTo(0.95, 12);
    expect(ratios).toEqual([0.3, 1, 0.5, 0.25, 0.95]);
    w.setEnabled(false);
    expect(el.style.display).toBe('none');
    expect(toggles).toEqual([true, false]);
  });

  it('HawkEyeWidget：无 2D 上下文时 update 不抛错；模式 / 陆地轮廓 / 缩略源可设置', () => {
    const w = new HawkEyeWidget();
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    expect(w.isDrawable).toBe(false);
    expect(w.mode).toBe('map');
    const cam = makeCamera();
    w.setCamera(cam);
    w.setLandOutlines([[{ lon: 110, lat: 30 }, { lon: 115, lat: 32 }]]);
    w.setThumbnailSource(makeElement('canvas') as unknown as HTMLCanvasElement);
    expect(() => w.update(0)).not.toThrow();
    w.setMode('thumbnail');
    expect(w.mode).toBe('thumbnail');
    expect(() => w.update(1000)).not.toThrow();
    expect(w.lastInfo.footprintPoints).toBe(0);
    expect(el.children[0].className).toBe('cg-widget-hawk-eye-canvas');
  });

  it('TourRecorderWidget：按间隔采样录制、回放逐帧 setView 到端点、seek、导入导出', () => {
    const w = new TourRecorderWidget();
    const el = w.mount(container as unknown as HTMLElement) as unknown as FakeElement;
    const label = el.children.find((c) => c.className === 'cg-widget-tour-label')!;
    const slider = el.children.find((c) => c.className === 'cg-widget-tour-slider')!;
    expect(() => w.startPlayback()).toThrow(/no recorded poses/);
    const states: string[] = [];
    w.onStateChange = (s) => states.push(s);
    const cam = makeCamera();
    w.bind(cam);
    const realSetView = cam.setView.bind(cam);
    let setViewCalls = 0;
    cam.setView = (o) => { setViewCalls++; realSetView(o); };
    cam.setView({ destination: { lon: 114, lat: 30.5, height: 50000 }, orientation: { heading: 0, pitch: -1, roll: 0 } });

    w.startRecording(1000);
    expect(w.isRecording).toBe(true);
    expect(w.frameCount).toBe(1);
    for (let i = 1; i <= 5; i++) {
      cam.setView({ destination: { lon: 114 + i * 0.1, lat: 30.5, height: 50000 }, orientation: { heading: 0, pitch: -1, roll: 0 } });
      w.tick(1000 + i * 50);
    }
    w.tick(1075); // 距上次 25 ms < 50 ms：不采样
    expect(w.frameCount).toBe(6);
    w.stopRecording();
    expect(w.state).toBe('idle');
    expect(w.durationSec).toBeCloseTo(0.25, 12);
    for (let i = 1; i < w.poses.length; i++) expect(w.poses[i].lon).toBeGreaterThan(w.poses[i - 1].lon);
    expect(label.textContent).toContain('6 帧');

    const before = setViewCalls;
    w.startPlayback(5000);
    expect(w.isPlaying).toBe(true);
    w.tick(5000); // t = 0
    w.tick(5125); // t = 0.125（中点）
    const mid = cameraPoseOf(cam);
    closeTo(mid.lon, 114.25, 6);
    w.tick(5400); // t = 0.4 ≥ 0.25 → 终点并停
    expect(w.isPlaying).toBe(false);
    expect(w.playheadSec).toBeCloseTo(0.25, 12);
    closeTo(cameraPoseOf(cam).lon, 114.5, 6);
    expect(setViewCalls - before).toBe(3);
    expect(states).toEqual(['recording', 'idle', 'playing', 'idle']);

    w.seek(0);
    closeTo(cameraPoseOf(cam).lon, 114, 6);
    expect(Number(slider.value)).toBe(0);
    w.seek(999);
    expect(w.playheadSec).toBeCloseTo(0.25, 12);
    expect(Number(slider.value)).toBe(1);

    const json = w.exportJson();
    const w2 = new TourRecorderWidget();
    w2.mount(container as unknown as HTMLElement);
    expect(() => w2.setPoses(parseTour(json))).not.toThrow();
    expect(w2.frameCount).toBe(6);
    expect(() => w2.setPoses([{ ...w2.poses[0], t: Number.NaN }])).toThrow(/finite/);
    expect(() => w2.setPoses([w2.poses[1], w2.poses[0]])).toThrow(/non-decreasing/);
    w.clear();
    expect(w.frameCount).toBe(0);
    expect(w.durationSec).toBe(0);
  });
});
