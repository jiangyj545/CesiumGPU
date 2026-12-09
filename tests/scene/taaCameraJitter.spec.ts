import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Scene } from '../../src/scene/Scene';
import { SsaoPass } from '../../src/scene/passes/SsaoPass';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { Context } from '../../src/renderer/Context';
import {
  CAMERA_UBO_SIZE,
  buildCameraRtcTail,
  writeCameraUniforms,
} from '../../src/renderer/CameraUniforms';
import type { CameraJitter } from '../../src/renderer/CameraUniforms';
import { taaJitter } from '../../src/scene/taaMath';

/**
 * taaCameraJitter.spec.ts — 相机 UBO 在 (TAA) 抖动下的契约（设计文档第 ② 波 §7 的 T2）。
 *
 * 本文件覆盖：T2-1（无 jitter ≡ 手抄原式）、T2-2（带 jitter ≡ f64(J·proj) × viewRot，
 * 且 hi/lo 不抖）、零抖动 ≡ 不传抖动、T2-4（**不传 jitter 时三份相机 UBO 全 84 个数
 * 与改动前写法逐位相同**——本批的硬完成判据）。
 *
 * T2-3（`scene.taa.enabled = true` 的端到端抖动）与 T2-5（`render({ temporal: false })`）
 * 属于后续批次（`scene.taa` 与 `temporal` 参数本批还不存在），不在这里。
 *
 * 逐位比较：UBO 载荷是 Float32Array，转成 Uint32Array 的比特模式再比——+0 / −0、NaN 载荷
 * 不同都算「不同」（Object.is 语义）。
 */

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
const SCENE_UBO_LABEL = 'Scene.CameraUBO';
const TRANSPARENT_UBO_LABEL = 'TransparentPass.CameraUBO';
const SSAO_UBO_LABEL = 'SsaoPass.CameraUBO';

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

// ── 记录型桩（transparentCameraRtcTail.spec.ts 的 makeHarness 同款）──────────────

interface RecordedWrite { label: string; f32: Float32Array }
interface Harness {
  context: Context;
  writes: RecordedWrite[];
  buffers: { label: string; size: number }[];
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

/** 可完整跑通 Scene.initialize() + Scene.render() 的记录型 harness。 */
function makeHarness(): Harness {
  const writes: RecordedWrite[] = [];
  const buffers: { label: string; size: number }[] = [];
  const passStub = makePassStub();
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => {
      buffers.push({ label: d.label ?? '', size: d.size });
      return { label: d.label ?? '', destroy: () => undefined };
    },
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
      writeBuffer: () => undefined,
      writeTexture: () => undefined,
      submit: () => undefined,
      copyExternalImageToTexture: () => undefined,
    },
  };
  const context = {
    device,
    canvas: { width: VIEW_W, height: VIEW_H },
    preferredFormat: 'bgra8unorm',
    initialized: true,
    deviceLost: false,
    get drawingBufferWidth() { return this.canvas.width; },
    get drawingBufferHeight() { return this.canvas.height; },
    createSampler: () => ({}),
    createShaderModule: () => ({}),
    writeBuffer: (buffer: { label?: string }, _offset: number, data: ArrayBufferView) => {
      const bytes = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
      writes.push({ label: buffer.label ?? '', f32: bytes.byteLength % 4 === 0 ? new Float32Array(bytes) : new Float32Array(0) });
    },
    getCurrentTextureView: () => ({}),
    submit: () => undefined,
    resize: () => undefined,
  } as unknown as Context;
  return { context, writes, buffers };
}

function lastWrite(writes: RecordedWrite[], label: string): Float32Array {
  for (let i = writes.length - 1; i >= 0; i--) {
    if (writes[i].label === label) return writes[i].f32;
  }
  throw new Error(`没有抓到写入 ${label} 的 writeBuffer 载荷`);
}

// ── 逐位比较 ──────────────────────────────────────────────────────────────────

const bitsScratch = new Float32Array(1);
const bitsView = new Uint32Array(bitsScratch.buffer);
function floatBits(x: number): number {
  bitsScratch[0] = x;
  return bitsView[0];
}
function bits(data: ArrayLike<number>, start = 0, end = data.length): number[] {
  const out: number[] = [];
  for (let i = start; i < end; i++) out.push(floatBits(data[i]));
  return out;
}

// ── 手抄参考（独立于被测代码）───────────────────────────────────────────────

/** 旧 Scene._uploadCameraUBO 的原式（不调用 buildCameraRtcTail）。 */
function legacyViewRotProj(camera: Camera): { viewRotProj: Float32Array; hi: number[]; lo: number[] } {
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
  return { viewRotProj: new Float32Array(m), hi: [hx, hy, hz], lo: [px - hx, py - hy, pz - hz] };
}

/**
 * 「改动前写法」的完整 84 f32 载荷：手抄的原式尾段 + writeCameraUniforms。
 * Scene / TransparentPass / SsaoPass 三份 UBO 都是它（它们的差别只有视口尺寸来源，
 * 而三者在这里都是 drawingBuffer 尺寸）。
 */
function legacyPayload(camera: Camera, w: number, h: number): Float32Array {
  const ref = legacyViewRotProj(camera);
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
    viewRotProjMatrix: ref.viewRotProj,
    positionHi: { x: ref.hi[0], y: ref.hi[1], z: ref.hi[2] },
    positionLo: { x: ref.lo[0], y: ref.lo[1], z: ref.lo[2] },
  });
  return data;
}

/** 「f32(f64(J·proj) × viewRot)」：抖动后的投影副本（f64）与 viewRot 相乘再存 f32。 */
function jitteredViewRotProj(camera: Camera, jitter: CameraJitter): Float32Array {
  const p = camera.projectionMatrix.values;
  const pj = Array.from(p);
  const jxNdc = (2 * jitter.x) / jitter.viewportWidth;
  const jyNdc = (2 * jitter.y) / jitter.viewportHeight;
  if (jitter.x !== 0) {
    pj[8] -= jxNdc * p[11];
    pj[12] -= jxNdc * p[15];
  }
  if (jitter.y !== 0) {
    pj[9] += jyNdc * p[11];
    pj[13] += jyNdc * p[15];
  }
  const v = camera.viewMatrix.values;
  const vr = [v[0], v[1], v[2], 0, v[4], v[5], v[6], 0, v[8], v[9], v[10], 0, 0, 0, 0, 1];
  const m = new Array<number>(16).fill(0);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += pj[k * 4 + r] * vr[c * 4 + k];
      m[c * 4 + r] = s;
    }
  }
  return new Float32Array(m);
}

// ── T2-1 ─────────────────────────────────────────────────────────────────────

describe('T2-1 无 jitter：buildCameraRtcTail(camera) ≡ 手抄原式（逐位）', () => {
  it.each(POSES)('$name', (pose) => {
    const camera = cameraAt(pose);
    const ref = legacyViewRotProj(camera);
    const tail = buildCameraRtcTail(camera);
    expect(Array.from(tail.viewRotProjMatrix)).toEqual(Array.from(ref.viewRotProj));
    for (let k = 0; k < 16; k++) expect(tail.viewRotProjMatrix[k]).toBe(ref.viewRotProj[k]);
    expect([tail.positionHi.x, tail.positionHi.y, tail.positionHi.z].map(floatBits)).toEqual(ref.hi.map(floatBits));
    expect([tail.positionLo.x, tail.positionLo.y, tail.positionLo.z].map(floatBits)).toEqual(ref.lo.map(floatBits));
  });
});

// ── T2-2 ─────────────────────────────────────────────────────────────────────

describe('T2-2 带 jitter：viewRotProj ≡ f32(f64(J·proj) × viewRot)，hi/lo 逐位不抖', () => {
  it.each(POSES)('$name：8 相', (pose) => {
    const camera = cameraAt(pose);
    const base = buildCameraRtcTail(camera);
    for (let phase = 0; phase < 8; phase++) {
      const j = taaJitter(phase, 1);
      const jitter: CameraJitter = { x: j.x, y: j.y, viewportWidth: VIEW_W, viewportHeight: VIEW_H };
      const tail = buildCameraRtcTail(camera, jitter);
      const want = jitteredViewRotProj(camera, jitter);
      for (let k = 0; k < 16; k++) {
        expect(tail.viewRotProjMatrix[k], `${pose.name} phase ${phase} [${k}]`).toBe(want[k]);
      }
      // 抖动只落在 viewRotProj：hi / lo 与不抖动逐位相同
      expect(tail.positionHi).toEqual(base.positionHi);
      expect(tail.positionLo).toEqual(base.positionLo);
      // 每个相位都有 jy ≠ 0 → P'[9] 必然改变
      expect(Array.from(tail.viewRotProjMatrix)).not.toEqual(Array.from(base.viewRotProjMatrix));
    }
  });
});

// ── 零抖动 / null / undefined ────────────────────────────────────────────────

describe('零抖动 / null / undefined ≡ 不传抖动（逐位；±0 也不动）', () => {
  it.each(POSES)('$name', (pose) => {
    const camera = cameraAt(pose);
    const base = buildCameraRtcTail(camera);
    const variants: Array<CameraJitter | null | undefined> = [
      { x: 0, y: 0, viewportWidth: VIEW_W, viewportHeight: VIEW_H },
      null,
      undefined,
    ];
    for (const variant of variants) {
      const tail = buildCameraRtcTail(camera, variant);
      expect(bits(tail.viewRotProjMatrix)).toEqual(bits(base.viewRotProjMatrix));
      expect(tail.positionHi).toEqual(base.positionHi);
      expect(tail.positionLo).toEqual(base.positionLo);
    }
  });
});

// ── T2-4 ─────────────────────────────────────────────────────────────────────

describe('T2-4 不传 jitter：三份相机 UBO 全 84 个数 ≡ 改动前写法（逐位）', () => {
  it('Scene.CameraUBO 与 TransparentPass.CameraUBO 同帧逐位相同，且都 = 旧载荷', async () => {
    const h = makeHarness();
    const scene = new Scene(h.context);
    placeCamera(scene.camera, POSES[0]);
    await scene.initialize();
    for (const pose of POSES) {
      placeCamera(scene.camera, pose);
      scene.render();
      const legacy = legacyPayload(scene.camera, VIEW_W, VIEW_H);
      const sceneUbo = lastWrite(h.writes, SCENE_UBO_LABEL);
      const passUbo = lastWrite(h.writes, TRANSPARENT_UBO_LABEL);
      expect(sceneUbo).toHaveLength(FLOATS);
      expect(passUbo).toHaveLength(FLOATS);
      expect(bits(sceneUbo), `${pose.name} Scene.CameraUBO ≠ 旧载荷`).toEqual(bits(legacy));
      expect(bits(passUbo), `${pose.name} TransparentPass.CameraUBO ≠ 旧载荷`).toEqual(bits(legacy));
    }
  });

  it('SsaoPass.CameraUBO 同样逐位 = 旧载荷（第三个 buildCameraRtcTail 调用方）', () => {
    for (const pose of POSES) {
      const h = makeHarness();
      const camera = cameraAt(pose);
      const pass = new SsaoPass(h.context, {} as GBufferPass);
      pass.updateCamera(camera);
      expect(h.buffers).toContainEqual({ label: SSAO_UBO_LABEL, size: CAMERA_UBO_SIZE });
      expect(bits(lastWrite(h.writes, SSAO_UBO_LABEL)), `${pose.name} SsaoPass.CameraUBO ≠ 旧载荷`)
        .toEqual(bits(legacyPayload(camera, VIEW_W, VIEW_H)));
    }
  });
});
