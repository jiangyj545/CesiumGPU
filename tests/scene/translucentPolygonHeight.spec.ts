/**
 * translucentPolygonHeight.spec.ts – 引擎契约：`polygon.height > 0 && alpha < 1`
 * 的实体图元在 WBOIT 透明通道**完整可画**（构建 → 透明通道 → 视锥不剔 →
 * drawTransparent 发出 drawIndexed）。
 *
 * 背景（2026-11-24，54_heatmap3D「热力柱任何视角都看不见」排查）。逐层探针
 * （专用 Chrome 9771，截图 .omc/tmp/fix/probe-c/p3_*、p4_*、p6_*）证明引擎
 * 这一侧没有丢画：
 *   - 292 块图元每帧全部进入 drawTransparent（48180 次/s = 292 × 165 fps），
 *     视锥 0 误剔，alwaysPassDepth 开关对像素数无影响（不是深度测试）；
 *   - 同机位放一块 6°×6°、height=0.015、alpha=0.72 的 polygon → 7500 km /
 *     3000 km / 300 km 三个机位都完整渲染（300 km 下 37.7 万像素）；
 *   - 150 km 机位下页面原参数的单块热力块清晰渲染；
 *   - 把页面足迹 ×111.32（即页面注释写的「柱半径 0.15°-0.65°」）后 292 块
 *     在默认机位全部显示。
 * 不可见 solely 因为页面足迹 `d = (0.15 + 0.5·w) / 111.32` 把度当成 km→deg
 * （实际 0.0013°-0.0058° = 0.3~1.3 km），7500 km 机位下投影边长 0.07 px
 * ——亚像素三角形盖不住任何像素中心，任何光栅化器都画不出来。
 *
 * 本 spec 把「引擎这一侧」的契约钉死，防止今后有人把它误当引擎 bug 改坏：
 *   1. 构建 + 路由：恰好 1 个 Primitive，translucent，走 addTransparentPrimitive
 *      而非 addPrimitive（opaque 管线不得持有它）；
 *   2. 几何：顶点全部落在半径 1+h 壳上、无 NaN，索引非空；
 *   3. 包围球：有限、半径 > 0，球心在单位球之外（相对球面瓦片永远朝向相机
 *      一侧 → depthCompare 'less' 可过）；
 *   4. 视锥：7500 km 俯视与 300 km 斜视两个真实 Camera 机位下均 intersectsSphere；
 *   5. 发出绘制：TransparentPass.execute（开启视锥剔除）对该图元记录到
 *      drawIndexed(indexCount)，随后 composite draw(3)；
 *   6. 诊断（根因的 可执行记录）：54 页原足迹在 7500 km 机位下投影边长
 *      < 0.15 px，而注释声称的 0.15° 足迹 ≥ 3 px。
 *
 * GPU-free：Context 用记录型桩，不触真实 WebGPU（同 polylineScreenSpaceWidth.spec）。
 */
import { describe, expect, it, vi } from 'vitest';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { PrimitiveCollection, type Primitive } from '../../src/scene/Primitive';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { Entity } from '../../src/dataSource/Entity';
import { Context } from '../../src/renderer/Context';
import { Frustum } from '../../src/renderer/Frustum';
import { Camera } from '../../src/scene/Camera';
import { TransparentPass } from '../../src/scene/passes/TransparentPass';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Color } from '../../src/math/Color';
import { PolygonGeometry } from '../../src/geometry/PolygonGeometry';

const VIEW_W = 1280;
const VIEW_H = 800;

// node 无 WebGPU 全局：构造只读位标志常量，stub 即可。
vi.stubGlobal('GPUBufferUsage', {
  VERTEX: 0x20, COPY_DST: 0x8, INDEX: 0x10, UNIFORM: 0x40, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUTextureUsage', {
  TEXTURE_BINDING: 0x4, COPY_DST: 0x8, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x4,
});
vi.stubGlobal('GPUColorWrite', { RED: 4 });
vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2 });

function stubDevice(): GPUDevice {
  return {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '' }),
    createSampler: () => ({}),
    createTexture: () => ({ createView: () => ({}) }),
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createRenderPipeline: (d: { label?: string }) => ({
      label: d.label,
      getBindGroupLayout: () => ({}),
    }),
    queue: { writeTexture: () => undefined },
  } as unknown as GPUDevice;
}

function stubContext(): Context {
  return {
    device: stubDevice(),
    drawingBufferWidth: VIEW_W,
    drawingBufferHeight: VIEW_H,
    writeBuffer: () => undefined,
    createSampler: () => ({}),
  } as unknown as Context;
}

/** 记录型 host：opaque / transparent 两条路由分别入列。 */
function makeVisualizer(context: Context, collection: EntityCollection) {
  const primitives = new PrimitiveCollection();
  const opaque: Primitive[] = [];
  const transparent: Primitive[] = [];
  const host: EntityVisualizerHost = {
    primitives,
    addPrimitive: (p) => { opaque.push(p); primitives.add(p); },
    addTransparentPrimitive: (p) => { transparent.push(p); primitives.add(p); },
    camera: { position: new Cartesian3(2, 0, 0), frustum: { fov: 1 } },
    viewportHeightPx: VIEW_H,
  };
  const visualizer = new EntityVisualizer(context, collection, host);
  return { visualizer, primitives, opaque, transparent };
}

/** 单位球近似经纬度（本 spec 只关心量级与相对关系，与现有 spec 同款）。 */
const onSphere = (lonDeg: number, latDeg: number): Cartesian3 => {
  const lon = lonDeg * Math.PI / 180, lat = latDeg * Math.PI / 180;
  return new Cartesian3(Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat));
};

/** 以 (lon, lat) 为中心、半边长 dDeg（度）的 4 角环（54 页热力块同款）。 */
const squareRing = (lon: number, lat: number, dDeg: number): Cartesian3[] => [
  onSphere(lon - dDeg, lat - dDeg), onSphere(lon + dDeg, lat - dDeg),
  onSphere(lon + dDeg, lat + dDeg), onSphere(lon - dDeg, lat + dDeg),
];

const HEIGHT = 0.015;            // 54 页高柱上限（≈ 96 km）
const ALPHA = 0.72;              // 54 页热力块透明度

function buildLiftedTranslucentPolygon(ring: Cartesian3[] = squareRing(113.5, 28, 0.5)) {
  const collection = new EntityCollection();
  collection.add(new Entity({
    polygon: { hierarchy: { positions: ring }, height: HEIGHT, color: new Color(1, 0, 0, ALPHA) },
  }));
  const { visualizer, opaque, transparent } = makeVisualizer(stubContext(), collection);
  visualizer.update(0.1);
  return { opaque, transparent };
}

/** 真实 Camera：{ lon, lat, height(米) } + heading/pitch，默认 frustum.fov 60°（Cesium 规则：作用于宽高较大边）。 */
function cameraAt(lon: number, lat: number, heightM: number, pitchDeg: number, aspect = VIEW_W / VIEW_H): Camera {
  const camera = new Camera();
  camera.setAspectRatio(aspect);
  camera.setView({
    destination: { lon, lat, height: heightM },
    orientation: { heading: 0, pitch: pitchDeg * Math.PI / 180, roll: 0 },
  });
  return camera;
}

// ── 1. 构建 + 路由 ───────────────────────────────────────────────────────────

describe('height > 0 且 alpha < 1 的 polygon 实体 → 透明通道', () => {
  it('恰好 1 个 Primitive；translucent；走 addTransparentPrimitive，opaque 列表为空', () => {
    const { opaque, transparent } = buildLiftedTranslucentPolygon();
    expect(opaque).toHaveLength(0);
    expect(transparent).toHaveLength(1);
    const prim = transparent[0];
    expect(prim.translucent).toBe(true);
    expect(prim.show).toBe(true);
    expect(prim.alwaysPassDepth).toBe(false);   // 普通半透明块不做穿深
    expect((prim as unknown as { _alpha: number })._alpha).toBeCloseTo(ALPHA, 12);
    expect((prim as unknown as { _screenHalfWidthCssPx: number })._screenHalfWidthCssPx).toBe(0); // 世界空间网格，非 ribbon
  });

  it('对照：同几何 alpha = 1 → 走 opaque G-Buffer 路由（89 页白模那一条）', () => {
    const collection = new EntityCollection();
    collection.add(new Entity({
      polygon: { hierarchy: { positions: squareRing(113.5, 28, 0.5) }, height: HEIGHT, color: new Color(1, 0, 0, 1) },
    }));
    const { opaque, transparent } = makeVisualizer(stubContext(), collection);
    expect(transparent).toHaveLength(0);
    expect(opaque).toHaveLength(1);
    expect(opaque[0].translucent).toBe(false);
  });
});

// ── 2. 几何 ─────────────────────────────────────────────────────────────────

describe('PolygonGeometry height > 0：顶点半径 = 1 + h', () => {
  it('4 顶点全部落在半径 1+h 壳上（误差 < 1e-6），8 float 全有限，索引 6（maxEdgeLength: 0）', () => {
    const ring = squareRing(113.5, 28, 0.5);
    // 本用例钉的是「环顶点半径 = 1 + h」的壳约定，与沿地表加密无关。方形边长
    // ~100 km 超过默认的 50 km 最长边上限（maxEdgeLength），默认会细分出中点
    // （顶点数 > 4），所以关掉加密保持原断言；加密本身见
    // tests/geometry/surfaceDensify.spec.ts。
    const buffers = PolygonGeometry.fromCartesianPositions(ring, { height: HEIGHT, maxEdgeLength: 0 });
    expect(buffers.vertexCount).toBe(4);
    expect(buffers.indexCount).toBe(6);
    for (let i = 0; i < buffers.vertexCount; i++) {
      const o = i * 8;
      const r = Math.hypot(buffers.vertices[o], buffers.vertices[o + 1], buffers.vertices[o + 2]);
      expect(Number.isFinite(r)).toBe(true);
      expect(r).toBeCloseTo(1 + HEIGHT, 6);
      for (let c = 0; c < 8; c++) expect(Number.isFinite(buffers.vertices[o + c])).toBe(true);
      // 法线 = 径向（与顶点同向）
      const n = Math.hypot(buffers.vertices[o + 3], buffers.vertices[o + 4], buffers.vertices[o + 5]);
      expect(n).toBeCloseTo(1, 5);
    }
  });
});

// ── 3. 包围球 ───────────────────────────────────────────────────────────────

describe('抬高半透明块的包围球（视锥剔除输入）', () => {
  it('有限、半径 > 0、球心模长 ≈ 1+h（在单位球之外 → 相对球面瓦片永远更靠近相机）', () => {
    const { transparent } = buildLiftedTranslucentPolygon();
    const bs = transparent[0].boundingSphere;
    expect(Number.isFinite(bs.center.x) && Number.isFinite(bs.center.y) && Number.isFinite(bs.center.z)).toBe(true);
    expect(Number.isFinite(bs.radius)).toBe(true);
    expect(bs.radius).toBeGreaterThan(0);
    const centreLen = Math.hypot(bs.center.x, bs.center.y, bs.center.z);
    // 球心 = AABB 中点：4 角在 (1+h) 壳上 → 中点模长 < 1+h（弦高），但必须 ≥ 单位球
    expect(centreLen).toBeLessThan(1 + HEIGHT);
    expect(centreLen).toBeGreaterThan(1.0);
    expect(bs.radius).toBeGreaterThan(1 + HEIGHT - centreLen); // 球包住整块（含抬高的四角）
  });
});

// ── 4. 视锥 ─────────────────────────────────────────────────────────────────

describe('真实 Camera 机位下的视锥剔除', () => {
  it('7500 km 俯视（54 页默认机位）：54 页足迹的热力块 intersectsSphere = true', () => {
    // 54 页最重的块：d = (0.15 + 0.5·1) / 111.32 度
    const d = (0.15 + 0.5) / 111.32;
    const { transparent } = buildLiftedTranslucentPolygon(squareRing(113.5, 28, d));
    const camera = cameraAt(113.5, 28, 7_500_000, -90);
    const frustum = Frustum.fromViewProjection(camera.viewProjectionMatrix);
    const bs = transparent[0].boundingSphere;
    expect(frustum.intersectsSphere(bs.center, bs.radius)).toBe(true);
  });

  it('300 km 斜视华中：视线落点处的热力块同样不被剔除', () => {
    const d = (0.15 + 0.5) / 111.32;
    // pitch -35° @ 300 km：视线落点在正北 ~428 km（≈ 3.9° 纬距）处
    const { transparent } = buildLiftedTranslucentPolygon(squareRing(113.5, 31.9, d));
    const camera = cameraAt(113.5, 28, 300_000, -35);
    const frustum = Frustum.fromViewProjection(camera.viewProjectionMatrix);
    const bs = transparent[0].boundingSphere;
    expect(frustum.intersectsSphere(bs.center, bs.radius)).toBe(true);
  });
});

// ── 5. 发出绘制 ─────────────────────────────────────────────────────────────

describe('TransparentPass.execute 发出绘制', () => {
  function recordingExecute(ring: Cartesian3[], camera: Camera): string[] {
    const log: string[] = [];
    const context = stubContext();
    const primitives = new PrimitiveCollection();
    // 与 Scene.addTransparentPrimitive 相同的接线：attach 成功后才入集合
    const pass = new TransparentPass(
      context,
      { getDepthView: () => ({}) } as never,
      primitives,
      VIEW_W, VIEW_H, 'rgba16float',
      () => true, // 开启视锥剔除（Scene.debugFrustumCulling 默认值）
    );
    pass.prepare();

    const collection = new EntityCollection();
    collection.add(new Entity({
      polygon: { hierarchy: { positions: ring }, height: HEIGHT, color: new Color(1, 0, 0, ALPHA) },
    }));
    const host: EntityVisualizerHost = {
      primitives,
      addPrimitive: () => undefined,
      addTransparentPrimitive: (p) => { if (pass.attachPrimitive(p)) primitives.add(p); },
      camera: { position: camera.position, frustum: { fov: camera.frustum.fov } },
      viewportHeightPx: VIEW_H,
    };
    new EntityVisualizer(context, collection, host).update(0.1);
    expect(primitives.transparent).toHaveLength(1);

    pass.updateCamera(camera);
    const passStub = {
      setPipeline: () => undefined,
      setBindGroup: () => undefined,
      setVertexBuffer: () => undefined,
      setIndexBuffer: () => undefined,
      drawIndexed: (n: number) => { log.push(`drawIndexed:${n}`); },
      draw: (n: number) => { log.push(`draw:${n}`); },
      end: () => undefined,
    };
    const encoder = {
      beginRenderPass: () => passStub,
    } as unknown as GPUCommandEncoder;
    pass.execute(encoder, {} as GPUTextureView);
    return log;
  }

  it('7500 km 俯视：累积 pass 对该图元 drawIndexed(6)，随后 composite draw(3)', () => {
    const d = (0.15 + 0.5) / 111.32;
    const camera = cameraAt(113.5, 28, 7_500_000, -90);
    expect(recordingExecute(squareRing(113.5, 28, d), camera)).toEqual(['drawIndexed:6', 'draw:3']);
  });

  it('300 km 斜视：视线落点处的热力块同样发出 drawIndexed(6)', () => {
    const d = (0.15 + 0.5) / 111.32;
    const camera = cameraAt(113.5, 28, 300_000, -35);
    expect(recordingExecute(squareRing(113.5, 31.9, d), camera)).toEqual(['drawIndexed:6', 'draw:3']);
  });

  it('对照（判别力）：相机背对地球时同一图元被视锥剔除 → 无 drawIndexed', () => {
    const d = (0.15 + 0.5) / 111.32;
    // 机位在地球另一侧（太平洋对跖点）朝上看：中国上空的块在视锥外
    const camera = cameraAt(-66.5, -28, 7_500_000, 90);
    expect(recordingExecute(squareRing(113.5, 28, d), camera)).toEqual([]);
  });
});

// ── 6. 诊断：根因的可执行记录 ───────────────────────────────────────────────

describe('54 页足迹在默认机位的投影边长（根因记录：亚像素）', () => {
  const projectedSidePx = (ring: Cartesian3[], camera: Camera): number => {
    const vp = camera.viewProjectionMatrix.values;
    const project = (p: Cartesian3): [number, number] => {
      const x = vp[0] * p.x + vp[4] * p.y + vp[8] * p.z + vp[12];
      const y = vp[1] * p.x + vp[5] * p.y + vp[9] * p.z + vp[13];
      const w = vp[3] * p.x + vp[7] * p.y + vp[11] * p.z + vp[15];
      return [((x / w) * 0.5 + 0.5) * VIEW_W, ((1 - y / w) * 0.5) * VIEW_H];
    };
    const [a, b, c] = [project(ring[0]), project(ring[1]), project(ring[3])];
    return Math.sqrt(Math.hypot(b[0] - a[0], b[1] - a[1]) * Math.hypot(c[0] - a[0], c[1] - a[1]));
  };

  it('页面原参数 d=(0.15+0.5w)/111.32（0.3~1.3 km 足迹）→ 边长 < 0.25 px（光栅化不出片元）', () => {
    // 像素尺度 = 2·h·tan(fovy/2)/H：16:10 视口下 frustum.fov 60° 按 Cesium 规则是横向角，
    // 纵向 ≈ 39.6° → 7500 km 处 ≈ 6.8 km/px（旧纵向 60° 口径 10.8 km/px）；最大 1.3 km 足迹
    // ≈ 0.18 px，仍是亚像素（页面足迹单位算错的根因记录不变）。
    const camera = cameraAt(113.5, 28, 7_500_000, -90);
    for (const w of [0.2, 0.5, 1.0]) {
      const d = (0.15 + 0.5 * w) / 111.32;
      expect(projectedSidePx(squareRing(113.5, 28, d), camera)).toBeLessThan(0.25);
    }
  });

  it('页面注释声称的 0.15°-0.65° 足迹 → 边长 ≥ 3 px（×111.32 后 292 块全部显示的同一算术）', () => {
    const camera = cameraAt(113.5, 28, 7_500_000, -90);
    for (const w of [0.2, 0.5, 1.0]) {
      const d = 0.15 + 0.5 * w;
      expect(projectedSidePx(squareRing(113.5, 28, d), camera)).toBeGreaterThanOrEqual(3);
    }
  });
});
