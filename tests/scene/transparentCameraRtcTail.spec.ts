import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Scene } from '../../src/scene/Scene';
import { TransparentPass } from '../../src/scene/passes/TransparentPass';
import type { GBufferPass } from '../../src/scene/passes/GBufferPass';
import type { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import {
  CAMERA_UBO_OFFSETS,
  CAMERA_UBO_SIZE,
  buildCameraRtcTail,
  writeCameraUniforms,
} from '../../src/renderer/CameraUniforms';
import { Cartesian3 } from '../../src/math/Cartesian3';

/**
 * transparentCameraRtcTail.spec.ts – TransparentPass 相机 UBO 的 RTC 尾段
 * （@240 viewRotProj / @304 camHi / @320 camLo）必须与 Scene 主相机缓冲逐位相同。
 *
 * 背景（2026-11-27）：三个图元着色器（GBuffer / Pick / Transparent）的世界坐标图元
 * 裁剪一律改成相机相对精度路径 clip = viewRotProj × (worldPos − camHi − camLo)。
 * Scene._uploadCameraUBO 与 PickPass._uploadCamera 一直在写尾段；
 * TransparentPass.updateCamera 此前只写到 nearFar，尾段全 0——着色器改完后若不补，
 * 半透明图元的裁剪坐标全 0、整片消失；补得和 Scene 不逐位相同，半透明图元拿去和
 * G-Buffer 深度做 `depthCompare: 'less'` 的那把尺子就和不透明图元差一个舍入量，
 * 贴地线 / 面的深度偏置又变成「噪声对噪声」。
 *
 * 三件事：
 *   ① buildCameraRtcTail（CameraUniforms.ts，供 TransparentPass 用）：与
 *      Scene._uploadCameraUBO 的原式（在本文件里独立重抄一遍，不调用被测函数）逐位
 *      相同；double-single 拆分自洽；viewRotProj × (p − hi − lo) 与旧的
 *      viewProjMatrix × p 对同一世界点给出同一裁剪坐标（不是转置 / 行列写反）；
 *   ② TransparentPass.updateCamera：记录型桩抓 writeBuffer 载荷——前 60 个数
 *      （@0–@239）与改动前逐位相同、只多了尾段；data[60..83] 与 ① 的参考逐位相同；
 *      相机移动后尾段跟着变；
 *   ③ 端到端：真实 Scene.initialize() + render() 跑一帧，同一帧里
 *      Scene._uploadCameraUBO 写进 Scene.CameraUBO 的尾段与 TransparentPass 写进
 *      TransparentPass.CameraUBO 的尾段逐位相同——两份都是引擎真实代码写的，不含手抄
 *      公式（Scene.ts / PickPass.ts 保持内联写法未改，这里就是它们与新函数的对账点）。
 *
 * 逐位比较用 Uint32Array 视图比 32 位比特模式（+0 / −0、NaN 载荷不同都算「不同」）。
 * 着色器侧（三个着色器的 flag=0 分支同式、struct 布局）见
 * tests/shaders/cameraUniformLayout.spec.ts。
 */

// node 环境无 WebGPU 运行时全局（sceneColorHdrFormat.spec 同款兜底）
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
const SCENE_UBO_LABEL = 'Scene.CameraUBO';
const TRANSPARENT_UBO_LABEL = 'TransparentPass.CameraUBO';
/** 相机 UBO 载荷长度（336 B / 4）。 */
const FLOATS = CAMERA_UBO_SIZE / 4;
/** 尾段在载荷里的下标区间 [TAIL_START, FLOATS) = data[60..83]（@240 起共 96 B）。 */
const TAIL_START = CAMERA_UBO_OFFSETS.viewRotProj >> 2;
/** camHi / camLo 的 w 槽（CPU 侧恒写 0）。 */
const CAM_HI_W = (CAMERA_UBO_OFFSETS.camHi >> 2) + 3;
const CAM_LO_W = (CAMERA_UBO_OFFSETS.camLo >> 2) + 3;

// ── 记录型桩 ──────────────────────────────────────────────────────────────────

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

/**
 * 可完整跑通 Scene.initialize() + Scene.render() 的记录型 harness
 * （tests/scene/sceneColorHdrFormat.spec.ts 同款桩，另抓 writeBuffer 载荷与
 * createBuffer 的 label / 大小）。
 */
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

/** 某 label 缓冲的最后一次 writeBuffer 载荷（没有就抛：桩没记到 = 测试写错）。 */
function lastWrite(writes: RecordedWrite[], label: string): Float32Array {
  for (let i = writes.length - 1; i >= 0; i--) {
    if (writes[i].label === label) return writes[i].f32;
  }
  throw new Error(`没有抓到写入 ${label} 的 writeBuffer 载荷`);
}

const writeCount = (writes: RecordedWrite[], label: string): number =>
  writes.filter((w) => w.label === label).length;

// ── 逐位比较 ──────────────────────────────────────────────────────────────────

const bitsScratch = new Float32Array(1);
const bitsView = new Uint32Array(bitsScratch.buffer);

/** 单个 f32 的 32 位比特模式（+0 / −0、NaN 载荷都区分）。 */
function floatBits(x: number): number {
  bitsScratch[0] = x;
  return bitsView[0];
}

/** data[start..end) 的比特模式序列——「逐位相同」用。 */
function bits(data: ArrayLike<number>, start = 0, end = data.length): number[] {
  const out: number[] = [];
  for (let i = start; i < end; i++) out.push(floatBits(data[i]));
  return out;
}

// ── 参考实现（独立重抄 Scene._uploadCameraUBO 的原式）──────────────────────────

interface RtcTailRef { viewRotProj: Float32Array; hi: Float32Array; lo: Float32Array }

/**
 * 按 Scene._uploadCameraUBO() 的原式独立重算 RTC 尾段（不调用 buildCameraRtcTail——
 * 那是被测对象）。算式、下标、累加顺序逐字照抄 Scene.ts：
 *   vr = view 的平移列置零；m[c][r] = Σ_k proj[k][r]·vr[c][k]（f64，k = 0..3 顺序
 *   累加）→ 存 f32；hi = fround(position)；lo = position − hi（存进 UBO 时舍入到 f32）。
 */
function sceneFormulaTail(camera: Camera): RtcTailRef {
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
  return {
    viewRotProj: new Float32Array(m),
    hi: new Float32Array([hx, hy, hz]),
    lo: new Float32Array([px - hx, py - hy, pz - hz]),
  };
}

/** 尾段 24 个 f32 按 writeCameraUniforms 的落位铺开：viewRotProj(16) | camHi(3 + pad 0) | camLo(3 + pad 0)。 */
function expectedTailBits(ref: RtcTailRef): number[] {
  return [...bits(ref.viewRotProj), ...bits(ref.hi), floatBits(0), ...bits(ref.lo), floatBits(0)];
}

// ── 机位 ──────────────────────────────────────────────────────────────────────

interface Pose { name: string; lon: number; lat: number; height: number; pitchDeg: number }

/** 真实机位：正俯视 3 km（检查 agent 复现「贴地线被影像吃掉」的机位）、斜视 30 km、高空 2 万 km。 */
const POSES: Pose[] = [
  { name: '北京上空 3 km 正俯视', lon: 116.4, lat: 39.9, height: 3_000, pitchDeg: -90 },
  { name: '30°N 斜视 30 km', lon: 110, lat: 30, height: 30_000, pitchDeg: -35 },
  { name: '赤道 2 万 km', lon: 0, lat: 0, height: 20_000_000, pitchDeg: -90 },
];

/** 把相机摆到指定机位（pitch = −90° 即正俯视）。 */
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

// ── ① buildCameraRtcTail ──────────────────────────────────────────────────────

describe('① buildCameraRtcTail：与 Scene._uploadCameraUBO 原式逐位相同', () => {
  it('偏移：尾段从 data[60]（@240）起，camHi = data[76]（@304）、camLo = data[80]（@320），载荷 84 × f32', () => {
    expect(CAMERA_UBO_OFFSETS.viewRotProj).toBe(240);
    expect(CAMERA_UBO_OFFSETS.camHi).toBe(304);
    expect(CAMERA_UBO_OFFSETS.camLo).toBe(320);
    expect(TAIL_START).toBe(60);
    expect(CAM_HI_W).toBe(79);
    expect(CAM_LO_W).toBe(83);
    expect(FLOATS).toBe(84);
  });

  it.each(POSES)('$name：16 + 3 + 3 个数与独立重算的参考逐位相同', (pose) => {
    const camera = cameraAt(pose);
    const ref = sceneFormulaTail(camera);
    const tail = buildCameraRtcTail(camera);
    expect(tail.viewRotProjMatrix).toHaveLength(16);
    expect(bits(tail.viewRotProjMatrix)).toEqual(bits(ref.viewRotProj));
    expect([tail.positionHi.x, tail.positionHi.y, tail.positionHi.z].map(floatBits)).toEqual(bits(ref.hi));
    expect([tail.positionLo.x, tail.positionLo.y, tail.positionLo.z].map(floatBits)).toEqual(bits(ref.lo));
  });

  it('double-single：hi = fround(position)、hi + lo 在 f64 里精确还原 position、|lo| ≤ ½ ULP(hi)', () => {
    for (const pose of POSES) {
      const camera = cameraAt(pose);
      const { positionHi, positionLo } = buildCameraRtcTail(camera);
      for (const axis of ['x', 'y', 'z'] as const) {
        const p = camera.position[axis];
        expect(positionHi[axis], `${pose.name} hi.${axis}`).toBe(Math.fround(p));
        expect(positionHi[axis] + positionLo[axis], `${pose.name} hi.${axis} + lo.${axis}`).toBe(p);
        // f32 在 [2^e, 2^(e+1)) 的刻度是 2^(e−23)：半个刻度 = 2^(e−24)
        const halfUlp = 2 ** (Math.floor(Math.log2(Math.abs(positionHi[axis]))) - 24);
        expect(Math.abs(positionLo[axis]), `${pose.name} |lo.${axis}| ≤ ½ ULP(hi)`).toBeLessThanOrEqual(halfUlp);
      }
    }
  });

  it('尾段自洽：viewRotProj × (p − hi − lo) 与旧的 viewProjMatrix × p 对同一世界点的裁剪坐标一致到舍入量级（不是转置 / 行列写反 / 忘置零平移列）', () => {
    /** f64 的 4×4 列主序矩阵 × 向量（矩阵元素取 f32 值当精确数）。 */
    const mul4 = (m: ArrayLike<number>, v: number[]): number[] => {
      const out = [0, 0, 0, 0];
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) out[r] += m[c * 4 + r] * v[c];
      }
      return out;
    };
    for (const pose of POSES) {
      const camera = cameraAt(pose);
      const tail = buildCameraRtcTail(camera);
      const hi = tail.positionHi, lo = tail.positionLo;
      // 相机正下方地表点及其东 / 北 0.05° 邻点——贴地线 / 影像瓦片顶点所在的那一类位置
      const points = [
        Cartesian3.fromDegreesNormalized(pose.lon, pose.lat, 0),
        Cartesian3.fromDegreesNormalized(pose.lon + 0.05, pose.lat, 0),
        Cartesian3.fromDegreesNormalized(pose.lon, pose.lat + 0.05, 0),
      ];
      // 两条路径只差 view 平移列 / 乘积矩阵元素的 f32 舍入：量级 ≈ ½ ULP(|相机位置|)
      // （|cam| ≈ 1 → 3e-8；2 万 km 机位 |cam| ≈ 4 → 2.4e-7）乘 O(1) 的投影系数。容差按
      // max(1, |cam|) 缩放；写错矩阵（转置 / 行列写反 / 忘置零平移列）是 O(1) 的差。
      const scale = Math.max(1, Math.hypot(camera.position.x, camera.position.y, camera.position.z));
      for (const p of points) {
        const viaRtc = mul4(tail.viewRotProjMatrix, [p.x - hi.x - lo.x, p.y - hi.y - lo.y, p.z - hi.z - lo.z, 1]);
        const viaViewProj = mul4(camera.viewProjectionMatrix.values, [p.x, p.y, p.z, 1]);
        for (let i = 0; i < 4; i++) {
          expect(Math.abs(viaRtc[i] - viaViewProj[i]), `${pose.name} clip[${i}]`).toBeLessThan(4e-6 * scale);
        }
        expect(viaViewProj[3], `${pose.name} 相机前方`).toBeGreaterThan(0);
      }
    }
  });
});

// ── ② TransparentPass.updateCamera ────────────────────────────────────────────

/** 只走 updateCamera 用到的成员（不 prepare：不建管线 / 纹理）。 */
function makePass(h: Harness): TransparentPass {
  return new TransparentPass(
    h.context,
    {} as GBufferPass,
    { transparent: [] } as unknown as PrimitiveCollection,
    VIEW_W,
    VIEW_H,
    'rgba16float',
  );
}

describe('② TransparentPass.updateCamera：只多了 RTC 尾段，前 60 个数不动', () => {
  it('相机缓冲 = TransparentPass.CameraUBO、大小 CAMERA_UBO_SIZE；内容变化的 updateCamera 各写一次 84 × f32', () => {
    const h = makeHarness();
    const pass = makePass(h);
    expect(h.buffers).toContainEqual({ label: TRANSPARENT_UBO_LABEL, size: CAMERA_UBO_SIZE });
    expect(writeCount(h.writes, TRANSPARENT_UBO_LABEL)).toBe(0);
    pass.updateCamera(cameraAt(POSES[0]));
    pass.updateCamera(cameraAt(POSES[1]));
    expect(writeCount(h.writes, TRANSPARENT_UBO_LABEL)).toBe(2);
    expect(lastWrite(h.writes, TRANSPARENT_UBO_LABEL)).toHaveLength(FLOATS);
  });

  it.each(POSES)('$name：data[60..83] 与按 Scene._uploadCameraUBO 原式独立算出的尾段逐位相同', (pose) => {
    const h = makeHarness();
    const camera = cameraAt(pose);
    makePass(h).updateCamera(camera);
    const data = lastWrite(h.writes, TRANSPARENT_UBO_LABEL);
    expect(bits(data, TAIL_START, FLOATS), 'TransparentPass 尾段 ≠ Scene 原式').toEqual(expectedTailBits(sceneFormulaTail(camera)));
    // 改动前这里全是 0（updateCamera 没传尾段，writeCameraUniforms 缺省不写）
    expect(bits(data, TAIL_START, FLOATS).some((b) => b !== 0)).toBe(true);
  });

  it.each(POSES)('$name：前 60 个数（@0–@239）与改动前逐位相同，camHi / camLo 的 w 槽 = 0', (pose) => {
    const h = makeHarness();
    const camera = cameraAt(pose);
    makePass(h).updateCamera(camera);
    const data = lastWrite(h.writes, TRANSPARENT_UBO_LABEL);
    // 改动前 updateCamera 的实参（不传 viewRotProjMatrix / positionHi / positionLo）
    const legacy = new Float32Array(FLOATS);
    writeCameraUniforms(legacy, {
      viewMatrix: camera.viewMatrix.values,
      projectionMatrix: camera.projectionMatrix.values,
      viewProjectionMatrix: camera.viewProjectionMatrix.values,
      position: camera.position,
      viewportWidth: VIEW_W,
      viewportHeight: VIEW_H,
      near: camera.frustum.near,
      far: camera.frustum.far,
    });
    expect(bits(data, 0, TAIL_START)).toEqual(bits(legacy, 0, TAIL_START));
    expect(bits(legacy, TAIL_START, FLOATS).every((b) => b === 0), '旧写法的尾段本就全 0').toBe(true);
    expect(data[CAM_HI_W]).toBe(0);
    expect(data[CAM_LO_W]).toBe(0);
  });

  it('相机移动后尾段跟着变：相机没动 → 载荷逐位不变（内容未变不再上传）；换机位 → 必上传且与新机位的参考逐位相同', () => {
    const h = makeHarness();
    const pass = makePass(h);
    const camera = cameraAt(POSES[0]);
    pass.updateCamera(camera);
    const before = bits(lastWrite(h.writes, TRANSPARENT_UBO_LABEL), TAIL_START, FLOATS);

    pass.updateCamera(camera); // 相机没动：幂等——W4 P2 逐位去重后内容未变就不再 writeBuffer
    expect(writeCount(h.writes, TRANSPARENT_UBO_LABEL), '内容未变不得重复上传').toBe(1);
    expect(bits(lastWrite(h.writes, TRANSPARENT_UBO_LABEL), TAIL_START, FLOATS)).toEqual(before);

    placeCamera(camera, POSES[1]);
    pass.updateCamera(camera);
    const after = bits(lastWrite(h.writes, TRANSPARENT_UBO_LABEL), TAIL_START, FLOATS);
    expect(after).not.toEqual(before);
    expect(after).toEqual(expectedTailBits(sceneFormulaTail(camera)));
    expect(writeCount(h.writes, TRANSPARENT_UBO_LABEL), '内容变了必须上传').toBe(2);
  });
});

// ── ③ 端到端：真实 Scene 同帧对账 ─────────────────────────────────────────────

describe('③ 端到端：同一帧里 Scene._uploadCameraUBO 与 TransparentPass.updateCamera 写出的 RTC 尾段逐位相同', () => {
  it('真实 Scene.initialize() + render()：两份相机缓冲的 data[60..83] 逐位相同；换机位再渲染一帧仍然相同', async () => {
    const h = makeHarness();
    const scene = new Scene(h.context);
    placeCamera(scene.camera, POSES[0]);
    await scene.initialize();
    expect(writeCount(h.writes, SCENE_UBO_LABEL)).toBe(0);
    expect(writeCount(h.writes, TRANSPARENT_UBO_LABEL)).toBe(0);

    scene.render();
    expect(writeCount(h.writes, SCENE_UBO_LABEL)).toBe(1);
    expect(writeCount(h.writes, TRANSPARENT_UBO_LABEL)).toBe(1);
    const sceneFrame1 = lastWrite(h.writes, SCENE_UBO_LABEL);
    const passFrame1 = lastWrite(h.writes, TRANSPARENT_UBO_LABEL);
    expect(sceneFrame1).toHaveLength(FLOATS);
    expect(passFrame1).toHaveLength(FLOATS);
    // 被测断言：TransparentPass 的尾段 ≡ Scene 的尾段（引擎两处真实代码，同帧同一相机）
    expect(passFrame1.slice(TAIL_START, FLOATS), 'TransparentPass 尾段 ≠ Scene 尾段')
      .toEqual(sceneFrame1.slice(TAIL_START, FLOATS));
    expect(bits(passFrame1, TAIL_START, FLOATS), 'TransparentPass 尾段 ≠ Scene 尾段（比特模式）')
      .toEqual(bits(sceneFrame1, TAIL_START, FLOATS));
    // Scene 那份与 ① 的手抄参考也逐位相同——参考确实抄对了，不是「两边一起错」
    expect(bits(sceneFrame1, TAIL_START, FLOATS)).toEqual(expectedTailBits(sceneFormulaTail(scene.camera)));

    placeCamera(scene.camera, POSES[1]);
    scene.render();
    expect(writeCount(h.writes, SCENE_UBO_LABEL)).toBe(2);
    expect(writeCount(h.writes, TRANSPARENT_UBO_LABEL)).toBe(2);
    const sceneFrame2 = lastWrite(h.writes, SCENE_UBO_LABEL);
    const passFrame2 = lastWrite(h.writes, TRANSPARENT_UBO_LABEL);
    expect(bits(passFrame2, TAIL_START, FLOATS)).toEqual(bits(sceneFrame2, TAIL_START, FLOATS));
    expect(bits(sceneFrame2, TAIL_START, FLOATS)).not.toEqual(bits(sceneFrame1, TAIL_START, FLOATS));
  });
});
