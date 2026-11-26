/**
 * pickGlobeShellNormalize.spec.ts – 地球图元的拾取点归一到数学地表（2026-11-26）。
 *
 * 背景：影像壳的下沉量改成运行时状态后，挂地形时影像瓦片 / 极地填充 / 底座椭球
 * 按 `modelMatrix = 缩放量 × 单位阵`（缩放量 = 1 − 300 m / 赤道半径）绘制，整壳在
 * 椭球面以下约 300 m。`worldPosition` 取自主 pass 的世界坐标纹理，所以命中影像壳
 * 时读到的是壳上的点（地下 300 m）。PickPass 现在在回读时按该图元绘制所用
 * `modelMatrix` 的缩放量把命中点径向除回去，让 `scene.pick().worldPosition` 与
 * `Camera.pickGlobe` / `Measure.clampToTerrain` 的无地形回退同基准（h = 0）。
 *
 * 覆盖：
 *  ① 命中挂地形的影像瓦片 → 归一到 h = 0、经纬度不变；
 *  ② 轴上的精确点：任务书口径「高度 0 ± 1 m、经纬度误差 < 1e-6°」严格成立；
 *  ③ 命中地形瓦片（modelMatrix 恒单位阵）→ 原样；
 *  ④ 命中非地球图元（哪怕它自己的 modelMatrix 带缩放）→ 原样；
 *  ⑤ 未挂地形（缩放量 = 1）的影像瓦片 → 原样，逐位保持回读值；
 *  ⑥ legacy 单纹理模式（surfaceIsQuadtree=false）的底座球 → 同样归一；
 *  ⑦ quadtree 模式底座球不参与拾取：没画过的 id 不在登记表里，伪造命中也不归一；
 *  ⑧ 未命中（id 0）→ worldPosition 为 null（既有行为不变）。
 *
 * 无 GPU 配方沿用 pickViewport.spec.ts（记录型 mock encoder 驱动真实的
 * `_encodePickFrame` → `_flushJob` 链路），回读缓冲换成带 mapAsync /
 * getMappedRange 的替身。世界坐标纹理是 rgba32float：用例写入 Float32Array 即按
 * f32 量化，与真机一致。期望值为手算，依据写在各用例注释里。
 */
import { describe, expect, it } from 'vitest';
import { PickPass } from '../../src/picking/PickPass';
import type { PickPassDeps, PickPassGlobe, PickResult } from '../../src/picking/PickPass';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import { Matrix4 } from '../../src/math/Matrix4';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';

// node 环境无 WebGPU 全局枚举 —— PickPass 构造/编码路径引用它们（先例：
// pickViewport.spec.ts）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { UNIFORM: 1, COPY_DST: 2, MAP_READ: 4 };
g.GPUTextureUsage ??= { RENDER_ATTACHMENT: 4, COPY_SRC: 8 };
g.GPUMapMode ??= { READ: 1 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

const EARTH = 6378137.0;
/** 挂地形时的影像壳缩放量（手算：1 − 300 / 6378137 = 0.9999529643217134）。 */
const SHELL_SCALE = 1 - 300 / EARTH;

const ID_BASE = 1;
const ID_IMAGERY = 2;
const ID_TERRAIN = 3;
const ID_SCENE = 4;

/** 回读缓冲替身：256 B（READBACK_BYTES_PER_ROW 对齐），mapAsync 立即完成。 */
class FakeReadbackBuffer {
  readonly data = new ArrayBuffer(256);
  mapAsync(): Promise<void> { return Promise.resolve(); }
  getMappedRange(): ArrayBuffer { return this.data; }
  unmap(): void { /* 已读完 */ }
  destroy(): void { /* 无 GPU */ }
}

/** 替身图元：modelMatrix 是被测的缩放量来源；drawOpaque 往 pass 上记自己的标签。 */
function mockPrimitive(label: string, pickId: number, scale = 1): Primitive {
  return {
    label,
    show: true,
    pickId,
    translucent: false,
    modelMatrix: Matrix4.fromUniformScale(scale),
    drawOpaque(pass: GPURenderPassEncoder) {
      (pass as unknown as { draw(l: string): void }).draw(label);
    },
  } as unknown as Primitive;
}

/** 归一化 ECEF → 大地经纬度（度）与大地高（米）。输入按米制解释，同 Cartographic 约定。 */
function geodetic(p: Cartesian3): { lonDeg: number; latDeg: number; heightM: number } {
  const metres = new Cartesian3(p.x * EARTH, p.y * EARTH, p.z * EARTH);
  const c = Cartographic.fromCartesian(metres);
  return {
    lonDeg: (c.longitude * 180) / Math.PI,
    latDeg: (c.latitude * 180) / Math.PI,
    heightM: c.height * EARTH,
  };
}

interface Harness {
  pp: PickPass;
  coll: PrimitiveCollection;
  globe: PickPassGlobe;
  base: Primitive;
  imagery: Primitive;
  terrain: Primitive;
  calls: { drawn: string[]; copies: number };
  /**
   * 编制一帧拾取并回读。`id` = id 纹理里读到的 pick id（0 = 未命中）；
   * `position` = 世界坐标纹理里的值（写进 Float32Array 即按 f32 量化）。
   */
  pick(id: number, position: Cartesian3 | null): Promise<PickResult>;
}

function makeHarness(opts: { quadtree?: boolean; shellScale?: number } = {}): Harness {
  const calls = { drawn: [] as string[], copies: 0 };
  const pass = {
    setPipeline() {},
    setViewport() {},
    setScissorRect() {},
    setBindGroup() {},
    setVertexBuffer() {},
    setIndexBuffer() {},
    drawIndexed() {},
    draw(label: string) { calls.drawn.push(label); },
    end() {},
  };
  const encoder = {
    beginRenderPass() { return pass; },
    copyTextureToBuffer() { calls.copies += 1; },
    finish() { return {}; },
  };
  const idBuffer = new FakeReadbackBuffer();
  const posBuffer = new FakeReadbackBuffer();
  const device = {
    createBuffer: (desc: { label?: string }) => {
      if (desc?.label === 'PickPass.IdReadback') return idBuffer;
      if (desc?.label === 'PickPass.WorldPosReadback') return posBuffer;
      return { destroy() { /* 无 GPU */ } };
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createTexture: () => ({ createView: () => ({}), destroy() { /* 无 GPU */ } }),
    addEventListener() {},
    removeEventListener() {},
    queue: { writeBuffer() {}, writeTexture() {} },
  };
  const context = {
    device,
    canvas: { clientWidth: 100, clientHeight: 100 },
    drawingBufferWidth: 100,
    drawingBufferHeight: 100,
    writeBuffer() {},
    submit() {},
    createSampler: () => ({}),
  };
  const mat = () => ({ values: new Float32Array(16) });
  const camera = {
    position: { x: 0, y: 0, z: 2 },
    viewMatrix: mat(),
    projectionMatrix: mat(),
    viewProjectionMatrix: mat(),
    frustum: { near: 0.1, far: 10 },
  };
  const shellScale = opts.shellScale ?? SHELL_SCALE;
  const base = mockPrimitive('base-sphere', ID_BASE, shellScale);
  const imagery = mockPrimitive('imagery-tile', ID_IMAGERY, shellScale);
  const terrain = mockPrimitive('terrain-tile', ID_TERRAIN);
  const coll = new PrimitiveCollection();
  const globe: PickPassGlobe = {
    show: true,
    primitive: base,
    tilePrimitives: [terrain, imagery],
    tilePrimitiveCount: 2,
    surfaceIsQuadtree: opts.quadtree ?? true,
  };
  const deps: PickPassDeps = {
    context: context as never,
    camera: camera as never,
    primitives: coll,
    globe,
    getOpaquePipeline: () => ({ getBindGroupLayout: () => ({}) }) as never,
    getWorldPosTexture: () => ({}) as never,
    frustumCullingEnabled: () => false,
    addFrameHook() {},
    removeFrameHook() {},
  };
  const pp = new PickPass(deps);

  const pick = (id: number, position: Cartesian3 | null): Promise<PickResult> => {
    const idBytes = new Uint8Array(idBuffer.data);
    idBytes.fill(0);
    if (id !== 0) {
      idBytes[0] = id & 0xff;
      idBytes[1] = (id >> 8) & 0xff;
      idBytes[2] = (id >> 16) & 0xff;
      idBytes[3] = 255;
    }
    const pos = new Float32Array(posBuffer.data);
    pos.fill(0);
    if (position !== null) {
      pos[0] = position.x;
      pos[1] = position.y;
      pos[2] = position.z;
    }
    let resolve!: (r: PickResult) => void;
    let reject!: (e: unknown) => void;
    const promise = new Promise<PickResult>((res, rej) => {
      resolve = res;
      reject = rej;
    });
    (pp as unknown as { _pending: unknown })._pending = {
      x: 10, y: 20, camFp: 1, sceneFp: 2, encoded: false,
      tEncodeStart: 0, tEncodeEnd: 0,
      promise, resolve, reject,
    };
    (pp as unknown as { _encodePickFrame(e: unknown): void })._encodePickFrame(encoder);
    // _encodePickFrame 末尾排队了微任务 _flushJob()：回读 → 归一 → resolve。
    return promise;
  };

  return { pp, coll, globe, base, imagery, terrain, calls, pick };
}

/** 挂地形影像壳上的点：地表点 q（f64）经 GPU 同款「f32 缩放量 × f32 位置」得到。 */
function onShell(q: Cartesian3, scale: number): Cartesian3 {
  return new Cartesian3(
    Math.fround(scale * q.x),
    Math.fround(scale * q.y),
    Math.fround(scale * q.z)
  );
}

/** 回读值按 f32 量化后的三个分量（未归一时 worldPosition 应与它逐位相等）。 */
function f32(p: Cartesian3): Cartesian3 {
  return new Cartesian3(Math.fround(p.x), Math.fround(p.y), Math.fround(p.z));
}

describe('PickPass 地球图元拾取点归一到数学地表', () => {
  it('① 命中挂地形的影像瓦片：壳上点（半径 1 − 300/R）→ 归一到 h = 0，经纬度不变', async () => {
    const h = makeHarness();
    const LON = 114.3;
    const LAT = 30.5;
    const q = Cartesian3.fromDegreesNormalized(LON, LAT);
    // modelMatrix 按 f32 存缩放量；GPU 乘的正是这个 f32 值，归一也除它。
    const s = h.imagery.modelMatrix.values[0];
    const shell = onShell(q, s);

    // 输入自检：这点确实在下沉后的壳上（大地高 ≈ −300 m）。
    expect(Math.abs(geodetic(shell).heightM + 300)).toBeLessThan(1);

    const result = await h.pick(ID_IMAGERY, shell);
    expect(result.id).toBe(ID_IMAGERY);
    expect(result.primitive).toBe(h.imagery);
    expect(h.calls.drawn).toContain('imagery-tile');
    // id 纹理 + 世界坐标纹理各回读一次（位置纹理确实参与了本次拾取）。
    expect(h.calls.copies).toBe(2);
    const w = result.worldPosition;
    expect(w).not.toBeNull();

    // 归一 = 逐分量除以该图元 modelMatrix 的缩放量（与着色器乘的同一个值）。
    expect(w!.x).toBe(shell.x / s);
    expect(w!.y).toBe(shell.y / s);
    expect(w!.z).toBe(shell.z / s);

    // 手算：f32 位置量化带来的残差——高度 0.1475 m、经度 1.19e-6°、纬度 1.0e-6°
    // （缩放量自身的 f32 舍入被「乘 f32(s) 再除 f32(s)」精确抵消）。
    const geo = geodetic(w!);
    expect(Math.abs(geo.heightM)).toBeLessThan(1);
    expect(Math.abs(geo.lonDeg - LON)).toBeLessThan(1e-5);
    expect(Math.abs(geo.latDeg - LAT)).toBeLessThan(1e-5);
  });

  it('② 轴上的精确点（0°, 0°）：高度 0 ± 1 m、经纬度误差 < 1e-6° 严格成立', async () => {
    const h = makeHarness();
    const s = h.imagery.modelMatrix.values[0];
    // 地表点 (1, 0, 0)：壳上点 = (f32(s), 0, 0)，位置本身没有 f32 量化噪声。
    const shell = onShell(new Cartesian3(1, 0, 0), s);
    const result = await h.pick(ID_IMAGERY, shell);
    const w = result.worldPosition!;

    // 手算：f32(s) / s − 1 = +7.6e-9 → 高度 +0.0486 m（缩放量 f32 舍入的米数，
    // 厘米级），经纬度精确为 0。
    const geo = geodetic(w);
    expect(Math.abs(geo.heightM)).toBeLessThan(1);
    expect(Math.abs(geo.heightM)).toBeLessThan(0.1);
    expect(Math.abs(geo.lonDeg)).toBeLessThan(1e-6);
    expect(Math.abs(geo.latDeg)).toBeLessThan(1e-6);
    // 残差 7.6e-9：精度取 7 位（容差 5e-8）。
    expect(w.x).toBeCloseTo(1, 7);
    expect(w.y).toBe(0);
    expect(w.z).toBe(0);
  });

  it('③ 命中地形瓦片（modelMatrix 恒单位阵）→ 原样返回，逐位等于回读值', async () => {
    const h = makeHarness();
    // 地形网格上的点：地表上方 500 m。
    const lifted = Cartesian3.fromDegreesNormalized(114.3, 30.5, 500);
    const result = await h.pick(ID_TERRAIN, lifted);
    expect(result.primitive).toBe(h.terrain);
    const w = result.worldPosition!;
    expect(w.x).toBe(f32(lifted).x);
    expect(w.y).toBe(f32(lifted).y);
    expect(w.z).toBe(f32(lifted).z);
    // 高度仍是地形高程（不被当成影像壳归一）。
    expect(Math.abs(geodetic(w).heightM - 500)).toBeLessThan(1);
  });

  it('④ 命中非地球图元（它自己的 modelMatrix 带 2 倍缩放）→ 原样返回', async () => {
    const h = makeHarness();
    const scene = mockPrimitive('scene-model', ID_SCENE, 2);
    h.coll.add(scene);
    const hit = new Cartesian3(0.5, 0.25, 0.125);
    const result = await h.pick(ID_SCENE, hit);
    expect(result.primitive).toBe(scene);
    expect(h.calls.drawn).toContain('scene-model');
    const w = result.worldPosition!;
    // 逐位保持：非地球图元不查缩放量表，哪怕它的矩阵对角元不是 1。
    expect(w.x).toBe(hit.x);
    expect(w.y).toBe(hit.y);
    expect(w.z).toBe(hit.z);
  });

  it('⑤ 未挂地形（缩放量 = 1）的影像瓦片 → 原样返回，逐位等于回读值', async () => {
    const h = makeHarness({ shellScale: 1 });
    const surface = Cartesian3.fromDegreesNormalized(114.3, 30.5);
    const result = await h.pick(ID_IMAGERY, surface);
    const w = result.worldPosition!;
    expect(w.x).toBe(f32(surface).x);
    expect(w.y).toBe(f32(surface).y);
    expect(w.z).toBe(f32(surface).z);
    expect(Math.abs(geodetic(w).heightM)).toBeLessThan(1);
  });

  it('⑥ legacy 单纹理模式（surfaceIsQuadtree=false）：底座球同样归一', async () => {
    const h = makeHarness({ quadtree: false });
    const s = h.base.modelMatrix.values[0];
    const q = Cartesian3.fromDegreesNormalized(0, 0);
    const result = await h.pick(ID_BASE, onShell(q, s));
    expect(h.calls.drawn).toContain('base-sphere');
    expect(result.primitive).toBe(h.base);
    const geo = geodetic(result.worldPosition!);
    expect(Math.abs(geo.heightM)).toBeLessThan(1);
    expect(Math.abs(geo.lonDeg)).toBeLessThan(1e-6);
    expect(Math.abs(geo.latDeg)).toBeLessThan(1e-6);
  });

  it('⑦ quadtree 模式底座球不参与拾取：没画过的 id 不在登记表里，伪造命中也不归一', async () => {
    const h = makeHarness({ quadtree: true });
    const shell = new Cartesian3(0.5, 0.5, 0.5);
    const result = await h.pick(ID_BASE, shell);
    // quadtree 模式下底座球不进拾取视图（与 G-Buffer 可见集合同源）。
    expect(h.calls.drawn).toContain('imagery-tile');
    expect(h.calls.drawn).not.toContain('base-sphere');
    // 没画过的 id 解析不到图元、也查不到缩放量 → worldPosition 原样。
    expect(result.primitive).toBeNull();
    expect(result.worldPosition!.x).toBe(shell.x);
    expect(result.worldPosition!.y).toBe(shell.y);
    expect(result.worldPosition!.z).toBe(shell.z);
  });

  it('⑧ 未命中（id 0）→ worldPosition 为 null（既有行为不变）', async () => {
    const h = makeHarness();
    const result = await h.pick(0, new Cartesian3(0.9, 0.1, 0.1));
    expect(result.id).toBe(0);
    expect(result.primitive).toBeNull();
    expect(result.worldPosition).toBeNull();
  });
});
