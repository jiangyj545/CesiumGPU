/**
 * frameFixedCost.spec.ts – W4 Stage-2 工人 E：两场景共享的每帧固定开销优化（阴影关闭守卫 /
 * UBO 去重与 scratch / pass 脚手架分配）的离线回归闸（无 GPU / 无 DOM，记录型桩）。
 *
 * 钉死四类事实；每条用例注释里标了「红-proof 变异点」= 把实现的哪一处改坏它必须变红：
 *  ① `ShadowMap.updateFrame` 在 `enabled=false` 时不碰任何级联字段；开启后行为不变；
 *  ② 相机 / 灯光 / 标注 / 背景 UBO：打包结果逐位不变 → 不再 `writeBuffer`；任一字段变化 →
 *     必写，且收到的字节与「每次新建数组的旧打包」逐位相同（尾段用手抄式独立重算对账）；
 *  ③ 复用安全：两个独立实例不共享 scratch / 上传快照；`buildCameraRtcTail` 就地重填 ≡ 分配版；
 *  ④ 脚手架：静止相机 G-Buffer 视锥不重提、空高斯集合零调用、无实体时 EntityVisualizer 不读布局。
 *
 * 逐位比较一律用 32 位比特模式（+0 / −0、NaN 载荷不同都算不同）。
 */
import { describe, expect, it, vi } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Scene } from '../../src/scene/Scene';
import { DirectionalLight } from '../../src/scene/DirectionalLight';
import { ShadowMap } from '../../src/shadow/ShadowMap';
import { Frustum } from '../../src/renderer/Frustum';
import { EntityVisualizer, type EntityVisualizerHost } from '../../src/scene/EntityVisualizer';
import { EntityCollection } from '../../src/dataSource/EntityCollection';
import { LightingPass } from '../../src/scene/passes/LightingPass';
import { TransparentPass } from '../../src/scene/passes/TransparentPass';
import { BackgroundPass, BACKGROUND_UNIFORM_BYTES } from '../../src/scene/passes/BackgroundPass';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import {
  CAMERA_UBO_SIZE,
  buildCameraRtcTail,
  createCameraRtcTailScratch,
  writeCameraUniforms,
  type CameraJitter,
} from '../../src/renderer/CameraUniforms';
import { OVERLAY_CAMERA_OFFSETS, OVERLAY_CAMERA_UBO_SIZE } from '../../src/shaders/OverlayShader';
import { Color } from '../../src/math/Color';
import { Cartesian3 } from '../../src/math/Cartesian3';

// node 环境无 WebGPU 运行时全局（transparentCameraRtcTail.spec 同款兜底）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= {
  TEXTURE_BINDING: 0x08, COPY_DST: 0x04, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x02,
};
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= {
  MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40,
  COPY_DST: 0x08, COPY_SRC: 0x04, STORAGE: 0x80,
};
g.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8 };

const VIEW_W = 1280;
const VIEW_H = 800;
const FLOATS = CAMERA_UBO_SIZE / 4;
const SCENE_UBO = 'Scene.CameraUBO';
const TRANS_UBO = 'TransparentPass.CameraUBO';
const LIGHT_CAM_UBO = 'LightingPass.CameraUBO';
const LIGHT_UBO = 'LightingPass.LightingUBO';
const OVERLAY_UBO = 'Overlay.CameraUBO';
const BG_UBO = 'BackgroundPass.UBO';

interface RecordedWrite { label: string; f32: Float32Array }
interface Harness {
  context: Context;
  canvas: { width: number; height: number };
  writes: RecordedWrite[];
}

/** RenderPass / ComputePass 通用空实现桩。 */
function makePassStub() {
  return {
    setPipeline: () => undefined,
    setComputePipeline: () => undefined,
    setBindGroup: () => undefined,
    setVertexBuffer: () => undefined,
    setIndexBuffer: () => undefined,
    draw: () => undefined,
    drawIndexed: () => undefined,
    dispatchWorkgroups: () => undefined,
    end: () => undefined,
  };
}

/** 可完整跑通 Scene.initialize() + Scene.render() 的记录型 harness（transparentCameraRtcTail.spec 同款）。 */
function makeHarness(): Harness {
  const writes: RecordedWrite[] = [];
  const passStub = makePassStub();
  const canvas = { width: VIEW_W, height: VIEW_H };
  const record = (buffer: { label?: string }, data: ArrayBufferView): void => {
    const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
    writes.push({ label: buffer.label ?? '', f32: new Float32Array(bytes) });
  };
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', size: d.size, destroy: () => undefined }),
    createTexture: () => ({ destroy: () => undefined, createView: () => ({}) }),
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createBindGroup: () => ({}),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createSampler: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => passStub,
      beginComputePass: () => passStub,
      copyTextureToTexture: () => undefined,
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: (buffer: { label?: string }, _offset: number, data: ArrayBufferView) => record(buffer, data),
      writeTexture: () => undefined,
      submit: () => undefined,
      copyExternalImageToTexture: () => undefined,
    },
  };
  const context = {
    device,
    canvas,
    preferredFormat: 'bgra8unorm',
    initialized: true,
    deviceLost: false,
    get drawingBufferWidth() { return canvas.width; },
    get drawingBufferHeight() { return canvas.height; },
    createSampler: () => ({}),
    createShaderModule: () => ({}),
    writeBuffer: (buffer: { label?: string }, _offset: number, data: ArrayBufferView) => record(buffer, data),
    getCurrentTextureView: () => ({}),
    submit: () => undefined,
    resize: () => undefined,
  } as unknown as Context;
  return { context, canvas, writes };
}

// ── 逐位比较 / 记录检索 ──────────────────────────────────────────────────────

const bitsScratch = new Float32Array(1);
const bitsView = new Uint32Array(bitsScratch.buffer);

/** 整段载荷的 32 位比特模式序列（+0 / −0、NaN 载荷都区分）。 */
function bits(data: ArrayLike<number>): number[] {
  const out: number[] = [];
  for (let i = 0; i < data.length; i++) {
    bitsScratch[0] = data[i];
    out.push(bitsView[0]);
  }
  return out;
}

/** 单个 f32 的 32 位比特模式（+0 / −0、NaN 载荷都区分）。 */
function floatBits(x: number): number {
  bitsScratch[0] = x;
  return bitsView[0];
}

function writeCount(h: Harness, label: string): number {
  let n = 0;
  for (const w of h.writes) if (w.label === label) n++;
  return n;
}

/** 某 label 缓冲的最后一次 writeBuffer 载荷（没有就抛：桩没记到 = 测试写错）。 */
function lastWrite(h: Harness, label: string): Float32Array {
  for (let i = h.writes.length - 1; i >= 0; i--) {
    if (h.writes[i].label === label) return h.writes[i].f32;
  }
  throw new Error(`没有抓到写入 ${label} 的 writeBuffer 载荷`);
}

// ── 机位与独立参考 ───────────────────────────────────────────────────────────

interface Pose { name: string; lon: number; lat: number; height: number; pitchDeg: number }
const POSES: Pose[] = [
  { name: '北京上空 3 km 正俯视', lon: 116.4, lat: 39.9, height: 3_000, pitchDeg: -90 },
  { name: '30°N 斜视 30 km', lon: 110, lat: 30, height: 30_000, pitchDeg: -35 },
  { name: '赤道 2 万 km', lon: 0, lat: 0, height: 20_000_000, pitchDeg: -90 },
];

function placeCamera(camera: Camera, pose: Pose): void {
  camera.setAspectRatio(VIEW_W / VIEW_H);
  camera.setView({
    destination: { lon: pose.lon, lat: pose.lat, height: pose.height },
    orientation: { heading: 0, pitch: (pose.pitchDeg * Math.PI) / 180, roll: 0 },
  });
}

const cameraAt = (pose: Pose): Camera => {
  const camera = new Camera();
  placeCamera(camera, pose);
  return camera;
};

interface TailRef { viewRotProj: Float32Array; hi: { x: number; y: number; z: number }; lo: { x: number; y: number; z: number } }

/**
 * RTC 尾段的独立重算（不调用 buildCameraRtcTail——那是被测对象；算式 / 下标 / 累加顺序逐字照抄
 * 2026-11-27 的 Scene._uploadCameraUBO 原式，transparentCameraRtcTail.spec 同款）。
 */
function referenceTail(camera: Camera): TailRef {
  const v = camera.viewMatrix.values;
  const vr = [v[0], v[1], v[2], 0, v[4], v[5], v[6], 0, v[8], v[9], v[10], 0, 0, 0, 0, 1];
  const pj = camera.projectionMatrix.values;
  const m = new Array<number>(16).fill(0);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += pj[k * 4 + r] * vr[c * 4 + k];
      m[c * 4 + r] = s;
    }
  }
  const px = camera.position.x, py = camera.position.y, pz = camera.position.z;
  const hx = Math.fround(px), hy = Math.fround(py), hz = Math.fround(pz);
  return { viewRotProj: new Float32Array(m), hi: { x: hx, y: hy, z: hz }, lo: { x: px - hx, y: py - hy, z: pz - hz } };
}

/** 改动前 Scene._uploadCameraUBO 的整份载荷（每次新建全零数组 + 手抄尾段）。 */
function sceneReferencePayload(camera: Camera, w: number, h: number): Float32Array {
  const t = referenceTail(camera);
  const data = new Float32Array(FLOATS);
  writeCameraUniforms(data, {
    viewMatrix: camera.viewMatrix.values,
    projectionMatrix: camera.projectionMatrix.values,
    viewProjectionMatrix: camera.viewProjectionMatrix.values,
    position: camera.position,
    viewportWidth: w,
    viewportHeight: h,
    near: camera.frustum.near,
    far: camera.frustum.far,
    viewRotProjMatrix: t.viewRotProj,
    positionHi: t.hi,
    positionLo: t.lo,
  });
  return data;
}

/** 改动前 LightingPass.updateCamera 的载荷（无尾段）。 */
function lightingReferencePayload(camera: Camera, w: number, h: number): Float32Array {
  const data = new Float32Array(FLOATS);
  writeCameraUniforms(data, {
    viewMatrix: camera.viewMatrix.values,
    projectionMatrix: camera.projectionMatrix.values,
    viewProjectionMatrix: camera.viewProjectionMatrix.values,
    position: camera.position,
    viewportWidth: w,
    viewportHeight: h,
    near: camera.frustum.near,
    far: camera.frustum.far,
  });
  return data;
}

/** 改动前 OverlayPass.updateCamera 的载荷（viewProj @0 + viewport @64 + params @80）。 */
function overlayReferencePayload(camera: Camera, w: number, h: number, jitterX = 0, jitterY = 0): Float32Array {
  const data = new Float32Array(OVERLAY_CAMERA_UBO_SIZE >> 2);
  const o = OVERLAY_CAMERA_OFFSETS;
  data.set(camera.viewProjectionMatrix.values, o.viewProj >> 2);
  data[o.viewport >> 2] = w;
  data[(o.viewport >> 2) + 1] = h;
  data[o.params >> 2] = Math.fround(1e-4); // OverlayPass.DEPTH_BIAS
  data[(o.params >> 2) + 1] = jitterX;
  data[(o.params >> 2) + 2] = jitterY;
  return data;
}

/** 改动前 LightingPass.updateLights 的载荷（每灯 12 float，其余 0；u32 灯数 @384 B）。 */
function lightsReferencePayload(lights: DirectionalLight[]): Float32Array {
  const data = new Float32Array(8 * 12 + 4);
  const count = Math.min(lights.length, 8);
  for (let i = 0; i < count; i++) {
    const l = lights[i];
    const [dx, dy, dz] = l.direction;
    const [cr, cg, cb] = l.color;
    const o = i * 12;
    data[o] = dx; data[o + 1] = dy; data[o + 2] = dz; data[o + 3] = 0;
    data[o + 4] = cr * l.intensity; data[o + 5] = cg * l.intensity; data[o + 6] = cb * l.intensity; data[o + 7] = 0;
    data[o + 8] = l.ambientIntensity; data[o + 9] = 0; data[o + 10] = 0; data[o + 11] = 0;
  }
  new Uint32Array(data.buffer, 8 * 12 * 4, 1)[0] = count;
  return data;
}

function makeTransparentPass(h: Harness): TransparentPass {
  return new TransparentPass(h.context, {} as GBufferPass, { transparent: [] } as unknown as PrimitiveCollection, VIEW_W, VIEW_H, 'rgba16float');
}

// ── ① ShadowMap：阴影关闭时 updateFrame 不跑级联拟合 ─────────────────────────

describe('① ShadowMap.updateFrame：enabled=false 不碰级联字段', () => {
  const camAtFar = (farM: number): Camera => {
    const camera = cameraAt(POSES[0]);
    // 先读一次投影矩阵（Camera 惰性重算 near/far；否则 frustum 还是构造期默认值，手改的 far 会被覆盖）
    void camera.projectionMatrix;
    camera.frustum.far = farM / Camera.EARTH_SCALE;
    return camera;
  };
  const LIGHT = { direction: [0.5, -0.3, -0.8] } as never;

  it('关闭：不改 splitEndsMetres / _rxData / 级联矩阵（红-proof：删掉 updateFrame 的 !this.enabled 守卫 → 本用例红）', () => {
    const shadow = new ShadowMap({} as unknown as Context);
    const internal = shadow as unknown as { _rxData: Float32Array; _viewProjs: { values: Float32Array }[] };
    const endsBefore = [...shadow.splitEndsMetres];
    const rxBefore = Array.from(internal._rxData);
    const vpBefore = internal._viewProjs.map((m) => bits(m.values));
    shadow.updateFrame(camAtFar(8000), [LIGHT]);
    shadow.updateFrame(camAtFar(50_000), [LIGHT]);
    expect([...shadow.splitEndsMetres]).toEqual(endsBefore);
    expect(Array.from(internal._rxData)).toEqual(rxBefore);
    expect(internal._viewProjs.map((m) => bits(m.values))).toEqual(vpBefore);
  });

  it('开启：行为不变（级联远边界随 far、receiver params.x=1）；关→开首帧即完整结果', () => {
    const shadow = new ShadowMap({} as unknown as Context);
    shadow.updateFrame(camAtFar(8000), [LIGHT]); // 关闭：不算（无增量状态可陈旧）
    shadow.enabled = true;
    shadow.updateFrame(camAtFar(8000), [LIGHT]);
    expect(shadow.splitEndsMetres[2]).toBeCloseTo(8000, 0);
    expect((shadow as unknown as { _rxData: Float32Array })._rxData[56]).toBe(1.0);
  });
});

// ── ② Scene 真实渲染：静止相机 / 灯光下，五份固定 UBO 只上传首帧 ─────────────

describe('② Scene 每帧固定 UBO 逐位去重（红-proof：删掉任一处比较循环 / 改 dirty 初值 → 次数断言红）', () => {
  it('两帧静止 = 各 1 次；换机位 = 四份相机 UBO 各 2 次（灯光载荷未变不重传）且载荷逐位等于独立参考；改灯光方向只重传 LightingUBO', async () => {
    const h = makeHarness();
    const scene = new Scene(h.context);
    const light = new DirectionalLight({ direction: [0.3, -0.8, 0.5] });
    scene.lights.push(light);
    placeCamera(scene.camera, POSES[0]);
    await scene.initialize();

    scene.render();
    scene.render(); // 第二帧：相机 / 灯光 / 视口全静止 → 五份 UBO 均应跳过上传
    const labels = [SCENE_UBO, TRANS_UBO, LIGHT_CAM_UBO, LIGHT_UBO, OVERLAY_UBO];
    for (const l of labels) expect(writeCount(h, l), `静止两帧后 ${l}`).toBe(1);

    expect(bits(lastWrite(h, SCENE_UBO)), 'Scene.CameraUBO ≠ 修改前载荷').toEqual(
      bits(sceneReferencePayload(scene.camera, VIEW_W, VIEW_H)));
    expect(bits(lastWrite(h, TRANS_UBO)), 'TransparentPass.CameraUBO ≠ 修改前载荷').toEqual(
      bits(sceneReferencePayload(scene.camera, VIEW_W, VIEW_H)));
    expect(bits(lastWrite(h, LIGHT_CAM_UBO)), 'LightingPass.CameraUBO ≠ 修改前载荷').toEqual(
      bits(lightingReferencePayload(scene.camera, VIEW_W, VIEW_H)));
    expect(bits(lastWrite(h, LIGHT_UBO)), 'LightingPass.LightingUBO ≠ 修改前载荷').toEqual(
      bits(lightsReferencePayload([...scene.lights]))); // Scene 自带默认方向光（intensity 1.2）+ 测试灯 = 2 盏
    expect(bits(lastWrite(h, OVERLAY_UBO)), 'Overlay.CameraUBO ≠ 修改前载荷').toEqual(
      bits(overlayReferencePayload(scene.camera, VIEW_W, VIEW_H)));

    placeCamera(scene.camera, POSES[1]);
    scene.render();
    // 换机位只影响相机 UBO；灯光载荷未变 → LightingUBO 仍只写过首帧那 1 次
    for (const l of [SCENE_UBO, TRANS_UBO, LIGHT_CAM_UBO, OVERLAY_UBO]) expect(writeCount(h, l), `换机位后 ${l}`).toBe(2);
    expect(writeCount(h, LIGHT_UBO), '换机位后 LIGHT_UBO 不得重写').toBe(1);
    expect(bits(lastWrite(h, SCENE_UBO))).toEqual(bits(sceneReferencePayload(scene.camera, VIEW_W, VIEW_H)));
    expect(bits(lastWrite(h, LIGHT_CAM_UBO))).toEqual(bits(lightingReferencePayload(scene.camera, VIEW_W, VIEW_H)));
    expect(bits(lastWrite(h, OVERLAY_UBO))).toEqual(bits(overlayReferencePayload(scene.camera, VIEW_W, VIEW_H)));

    // 相机不动、只改灯光方向 → 仅 LightingUBO 再写一次，其余保持去重
    light.direction = [-0.2, -0.5, 0.9];
    scene.render();
    expect(writeCount(h, LIGHT_UBO), '只改灯 → LightingUBO 恰再写一次').toBe(2);
    expect(bits(lastWrite(h, LIGHT_UBO))).toEqual(bits(lightsReferencePayload([...scene.lights])));
    for (const l of [SCENE_UBO, TRANS_UBO, LIGHT_CAM_UBO, OVERLAY_UBO]) {
      expect(writeCount(h, l), `只改灯时 ${l} 不得重写`).toBe(2);
    }
  });
});

// ── ③ buildCameraRtcTail 就地重填（scratch）与复用安全 ───────────────────────

describe('③ buildCameraRtcTail 就地重填（scratch）≡ 分配版（逐位）', () => {
  it.each(POSES)('$name：无抖动 / null / 零抖动 / 8 个抖动相都逐位相同、返回同一壳', (pose) => {
    const camera = cameraAt(pose);
    const scratch = createCameraRtcTailScratch();
    const jitters: (CameraJitter | null | undefined)[] = [
      undefined, null, { x: 0, y: 0, viewportWidth: VIEW_W, viewportHeight: VIEW_H },
    ];
    for (let i = 0; i < 8; i++) {
      jitters.push({ x: Math.cos(i) * 0.5, y: Math.sin(i) * 0.5, viewportWidth: VIEW_W, viewportHeight: VIEW_H });
    }
    for (const j of jitters) {
      const ref = buildCameraRtcTail(camera, j);
      const got = buildCameraRtcTail(camera, j, scratch);
      const tag = `jitter=${JSON.stringify(j)}`;
      expect(got, tag).toBe(scratch);
      expect(bits(got.viewRotProjMatrix), tag).toEqual(bits(ref.viewRotProjMatrix));
      expect([got.positionHi.x, got.positionHi.y, got.positionHi.z].map(floatBits), tag)
        .toEqual([ref.positionHi.x, ref.positionHi.y, ref.positionHi.z].map(floatBits));
      expect([got.positionLo.x, got.positionLo.y, got.positionLo.z].map(floatBits), tag)
        .toEqual([ref.positionLo.x, ref.positionLo.y, ref.positionLo.z].map(floatBits));
    }
  });

  it('相机移动后同一壳被整体覆盖（无上一机位残留）', () => {
    const scratch = createCameraRtcTailScratch();
    const cam = cameraAt(POSES[0]);
    buildCameraRtcTail(cam, undefined, scratch);
    placeCamera(cam, POSES[1]);
    const got = buildCameraRtcTail(cam, undefined, scratch);
    const ref = buildCameraRtcTail(cam);
    expect(bits(got.viewRotProjMatrix)).toEqual(bits(ref.viewRotProjMatrix));
    expect([got.positionHi.x, got.positionHi.y, got.positionHi.z].map(floatBits))
      .toEqual([ref.positionHi.x, ref.positionHi.y, ref.positionHi.z].map(floatBits));
    expect([got.positionLo.x, got.positionLo.y, got.positionLo.z].map(floatBits))
      .toEqual([ref.positionLo.x, ref.positionLo.y, ref.positionLo.z].map(floatBits));
  });
});

describe('③b 复用安全：两个独立实例不共享 scratch / 上传快照', () => {
  it('TransparentPass A/B：各自首帧都必写、互不污染快照（红-proof：快照改模块级共享 → B 首帧被误跳过）', () => {
    const h = makeHarness();
    const a = makeTransparentPass(h);
    const b = makeTransparentPass(h);
    const camA = cameraAt(POSES[0]);
    const camB = cameraAt(POSES[1]);
    a.updateCamera(camA);
    expect(writeCount(h, TRANS_UBO)).toBe(1);
    b.updateCamera(camB); // B 自己的首帧：必须上传
    expect(writeCount(h, TRANS_UBO)).toBe(2);
    expect(bits(lastWrite(h, TRANS_UBO))).toEqual(bits(sceneReferencePayload(camB, VIEW_W, VIEW_H)));
    a.updateCamera(camA); // A 的快照未被 B 污染 → 仍去重
    a.updateCamera(camA);
    expect(writeCount(h, TRANS_UBO)).toBe(2);
  });
});

// ── ④ LightingPass：updateLights / updateCamera 逐位去重与复用清零 ────────────

describe('④ LightingPass 逐位去重（红-proof：删比较循环 / 删 data.fill(0) → 对应断言红）', () => {
  const makeLP = (h: Harness): LightingPass => new LightingPass(h.context, {} as GBufferPass, 'rgba16float');

  it('灯光：同内容不重写；改 intensity / 增灯 / 减灯 必写且逐位等于参考；多→少时多余槽必须清零', () => {
    const h = makeHarness();
    const lp = makeLP(h);
    const l1 = new DirectionalLight({ direction: [0.3, -0.8, 0.5], color: [1, 0.5, 0.25], intensity: 1, ambientIntensity: 0.05 });
    const l2 = new DirectionalLight({ direction: [-0.4, -0.6, 0.7], color: [0.2, 0.9, 0.4], intensity: 2, ambientIntensity: 0.1 });

    lp.updateLights([l1]);
    lp.updateLights([l1]);
    expect(writeCount(h, LIGHT_UBO)).toBe(1);
    expect(bits(lastWrite(h, LIGHT_UBO))).toEqual(bits(lightsReferencePayload([l1])));

    l1.intensity = 2.5;
    lp.updateLights([l1]);
    expect(writeCount(h, LIGHT_UBO)).toBe(2);
    expect(bits(lastWrite(h, LIGHT_UBO))).toEqual(bits(lightsReferencePayload([l1])));

    lp.updateLights([l1, l2]);
    expect(writeCount(h, LIGHT_UBO)).toBe(3);
    expect(bits(lastWrite(h, LIGHT_UBO))).toEqual(bits(lightsReferencePayload([l1, l2])));

    lp.updateLights([l1]); // 2 灯 → 1 灯：复用缓冲若不清零，第二槽会残留 l2
    expect(writeCount(h, LIGHT_UBO)).toBe(4);
    const payload = lastWrite(h, LIGHT_UBO);
    expect(bits(payload)).toEqual(bits(lightsReferencePayload([l1])));
    expect(Array.from(payload.subarray(12, 24)).every((v) => v === 0), '多余的灯光槽必须清零').toBe(true);
  });

  it('相机：同内容不重写；换机位 / 改视口 必写且逐位等于参考（含 0 填充槽）', () => {
    const h = makeHarness();
    const lp = makeLP(h);
    const cam = cameraAt(POSES[0]);
    lp.updateCamera(cam);
    lp.updateCamera(cam);
    expect(writeCount(h, LIGHT_CAM_UBO)).toBe(1);
    expect(bits(lastWrite(h, LIGHT_CAM_UBO))).toEqual(bits(lightingReferencePayload(cam, VIEW_W, VIEW_H)));

    placeCamera(cam, POSES[1]);
    lp.updateCamera(cam);
    expect(writeCount(h, LIGHT_CAM_UBO)).toBe(2);
    expect(bits(lastWrite(h, LIGHT_CAM_UBO))).toEqual(bits(lightingReferencePayload(cam, VIEW_W, VIEW_H)));

    h.canvas.width = 640; // 视口变了、相机没动 → 必须重写
    lp.updateCamera(cam);
    expect(writeCount(h, LIGHT_CAM_UBO)).toBe(3);
    expect(bits(lastWrite(h, LIGHT_CAM_UBO))).toEqual(bits(lightingReferencePayload(cam, 640, VIEW_H)));
  });
});

// ── ⑤ BackgroundPass：颜色净化零分配 + UBO 去重 + 描述符复用 ─────────────────

describe('⑤ BackgroundPass 逐位去重与描述符复用（红-proof：删 dirty 判断 → 次数翻倍；净化漏 NaN → 载荷红）', () => {
  function makeBgHarness() {
    const writes: RecordedWrite[] = [];
    const passes: { colorViews: GPUTextureView[]; depthView: GPUTextureView | undefined }[] = [];
    const buffers: { label: string; size: number }[] = [];
    const depthView = { tag: 'depth' } as unknown as GPUTextureView;
    const device = {
      createBuffer: (d: GPUBufferDescriptor) => {
        const b = { label: d.label ?? '', size: d.size, destroy: vi.fn() };
        buffers.push(b);
        return b as unknown as GPUBuffer;
      },
      createShaderModule: () => ({}),
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createBindGroup: () => ({}),
      createRenderPipeline: () => ({}),
      createSampler: () => ({}),
      queue: {
        writeBuffer: (buffer: { label?: string }, _o: number, data: ArrayBufferView) => {
          const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
          writes.push({ label: buffer.label ?? '', f32: new Float32Array(bytes) });
        },
      },
    };
    let depthCalls = 0;
    const encoder = {
      beginRenderPass: (desc: GPURenderPassDescriptor) => {
        const colors = Array.from(desc.colorAttachments as Iterable<GPURenderPassColorAttachment>).map((a) => a.view);
        const ds = desc.depthStencilAttachment as GPURenderPassDepthStencilAttachment | null | undefined;
        passes.push({ colorViews: colors, depthView: ds?.view });
        return makePassStub();
      },
    } as unknown as GPUCommandEncoder;
    const context = { device, preferredFormat: 'bgra8unorm' } as unknown as Context;
    const gbuffer = {
      getDepthView: () => { depthCalls++; return depthView; },
    } as unknown as GBufferPass;
    const of = (label: string) => writes.filter((w) => w.label === label);
    const lastOf = (label: string) => of(label)[of(label).length - 1].f32;
    return { context, encoder, writes, passes, buffers, depthView, gbuffer, of, lastOf, depthCalls: () => depthCalls };
  }

  it('同色同格式：UBO 只写首帧，但每帧仍编码 render pass；改色 / 改格式必写且载荷等于新参考；纯黑不编码不写', () => {
    const bg = makeBgHarness();
    const p = new BackgroundPass(bg.context, bg.gbuffer);
    const color = new Color(0.2, 0.3, 0.4, 1);
    p.setColor(color);
    const target = { tag: 'target' } as unknown as GPUTextureView;
    p.execute(bg.encoder, target, 0);
    p.execute(bg.encoder, target, 0);
    expect(bg.of(BG_UBO)).toHaveLength(1);
    expect(bg.buffers.map((b) => [b.label, b.size])).toEqual([[BG_UBO, BACKGROUND_UNIFORM_BYTES]]);
    expect(Array.from(bg.lastOf(BG_UBO))).toEqual([Math.fround(0.2), Math.fround(0.3), Math.fround(0.4), 1, 0, 0, 0, 0]);
    expect(bg.passes).toHaveLength(2);
    expect(bg.passes[0].colorViews).toEqual([target]);
    expect(bg.passes[0].depthView).toBe(bg.depthView);
    expect(bg.passes[1].colorViews).toEqual([target]);
    expect(bg.passes[1].depthView).toBe(bg.depthView);
    expect(bg.depthCalls()).toBe(2); // 深度视图每帧现取（resize 后自动换新视图）

    color.blue = 0.9; // 原地改色 → 下一帧必写
    p.execute(bg.encoder, target, 0);
    expect(bg.of(BG_UBO)).toHaveLength(2);
    expect(bg.lastOf(BG_UBO)[2]).toBe(Math.fround(0.9));

    p.setTargetFormat('rgba16float'); // 线性标志 0 → 1 必写
    p.execute(bg.encoder, target, 0);
    expect(bg.of(BG_UBO)).toHaveLength(3);
    expect(bg.lastOf(BG_UBO)[4]).toBe(1);

    p.setColor(new Color(0, 0, 0, 1)); // 纯黑 = 关闭
    expect(p.active).toBe(false);
    p.execute(bg.encoder, target, 0);
    expect(bg.of(BG_UBO)).toHaveLength(3);
    expect(bg.passes).toHaveLength(4);
  });

  it('颜色净化（零分配路径）：NaN / 负数 → 0、alpha 夹 [0,1]，与旧 sanitizeBackgroundColor 同语义', () => {
    const bg = makeBgHarness();
    const p = new BackgroundPass(bg.context, bg.gbuffer);
    p.setColor(new Color(Number.NaN, -1, 0.2, 7));
    expect(p.active).toBe(true);
    p.execute(bg.encoder, {} as GPUTextureView, 0);
    expect(Array.from(bg.lastOf(BG_UBO))).toEqual([0, 0, Math.fround(0.2), 1, 0, 0, 0, 0]);
    expect(bg.passes).toHaveLength(1);
  });
});

// ── ⑥ 脚手架：静止相机不重提视锥、空高斯集合零调用、无实体不读布局 ────────────

describe('⑥ pass 脚手架分配', () => {
  it('GBufferPass：静止相机 2 帧只提取 1 次视锥；相机一动即重提（红-proof：去掉缓存 → 静止两帧 = 2 次）', async () => {
    const h = makeHarness();
    const scene = new Scene(h.context);
    placeCamera(scene.camera, POSES[0]);
    await scene.initialize();
    const spy = vi.spyOn(Frustum, 'fromViewProjection');
    try {
      scene.render();
      scene.render();
      expect(spy).toHaveBeenCalledTimes(1);
      placeCamera(scene.camera, POSES[1]);
      scene.render();
      expect(spy).toHaveBeenCalledTimes(2);
    } finally {
      spy.mockRestore();
    }
  });

  it('SplatPass：空集合且无分块层时不调 collection.update / visible（红-proof：删早退 → 两个 spy 各命中）', async () => {
    const h = makeHarness();
    const scene = new Scene(h.context);
    placeCamera(scene.camera, POSES[0]);
    await scene.initialize();
    const coll = (scene.splatPass as unknown as {
      _collection: { update: (..._a: unknown[]) => void; visible: () => unknown[] };
    })._collection;
    const updateSpy = vi.spyOn(coll, 'update');
    const visibleSpy = vi.spyOn(coll, 'visible');
    scene.render();
    scene.render();
    expect(updateSpy).not.toHaveBeenCalled();
    expect(visibleSpy).not.toHaveBeenCalled();
    updateSpy.mockRestore();
    visibleSpy.mockRestore();
  });

  it('EntityVisualizer：无被跟踪实体时 update 不读宿主 viewportHeightPx（红-proof：删早退 → reads > 0）', () => {
    let reads = 0;
    const host: EntityVisualizerHost = {
      primitives: { remove: () => undefined } as unknown as PrimitiveCollection,
      addPrimitive: () => undefined,
      addTransparentPrimitive: () => undefined,
      camera: { position: new Cartesian3(1, 0, 0), frustum: { fov: 1 } },
      get viewportHeightPx() { reads++; return 800; },
    };
    const visualizer = new EntityVisualizer({} as Context, new EntityCollection(), host);
    visualizer.update(1.5);
    visualizer.update(2.5);
    expect(reads).toBe(0);
    expect(visualizer.visualCount).toBe(0);
  });
});
