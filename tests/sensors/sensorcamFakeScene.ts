/**
 * sensorcamFakeScene.ts —— SensorCam 在 node（无 WebGPU / DOM）下的最小假场景（测试辅助，非 spec）。
 *
 * SensorCam 的采集路径（captureDeferred → renderEyeGpu → Worker 编码的同进程降级）在
 * node 里可以整条跑通，只缺四样运行时：GPU 设备、主画布、OffscreenCanvas、window。
 * 这里给出行为可控的最小替身，供 sensorcam-size-guard / sensorcam-motion-blur 两组
 * spec 复用（不复制粘贴）：
 *  - 主画布 FakeCanvas：带 width/height 的像素缓冲；`scene.render()` 按「相机位置」写一幅
 *    确定性图案——同一位姿画面相同、不同位姿画面不同，运动模糊的平均结果才能逐像素核对；
 *  - G-Buffer 陷阱（让「depth / seg / normal 取名义帧」的断言敏感）：每次 render 给深度附件、
 *    拾取 id 平面、法向附件写入**该次渲染的序号**；`scene.render()` 像引擎 Scene.render 一样
 *    真正执行 scene.frameHooks——SensorCam 的 depth / normal 读回拷贝就在这里发生。于是：
 *    若 SensorCam 没在名义渲染后摘掉钩子、子样本渲染时再次触发拷贝，或拾取平面被子样本
 *    重画，读回内容就会带上子样本的序号（≠ 名义渲染的 0），断言即红；
 *  - 假拾取 pass 与真实 PickPass 同约定：pick() 挂起作业，之后第一次 render 编码 id 平面，
 *    debugDumpPickTexture 读当前平面；
 *  - device.createBuffer：每个缓冲独占一份 ArrayBuffer，mapAsync 立即完成。
 * 相机用引擎真实的 Camera（纯数学）：capture 的相机保存 / 还原、near/far 锁定分支一并被测到。
 */
import { vi } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import type { Scene } from '../../src/scene/Scene';
import type { SensorPose } from '../../src/sensors/SensorCam';

/** 主画布替身：带 width/height 的像素缓冲 + toDataURL 兜底（无 OffscreenCanvas 的环境才走）。 */
export class FakeCanvas {
  width: number;
  height: number;
  clientWidth: number;
  clientHeight: number;
  pixels: Uint8ClampedArray;
  toDataUrlCalls = 0;

  constructor(width: number, height: number) {
    this.width = width;
    this.height = height;
    this.clientWidth = width;
    this.clientHeight = height;
    this.pixels = new Uint8ClampedArray(width * height * 4);
  }

  toDataURL(): string {
    this.toDataUrlCalls += 1;
    return 'data:image/png;base64,FAKE';
  }
}

/** OffscreenCanvas 替身（经 installSensorCamNodeGlobals 注册为全局）。 */
export class FakeOffscreenCanvas {
  width: number;
  height: number;
  private readonly _pixels: Uint8ClampedArray;

  constructor(width: number, height: number) {
    this.width = width;
    this.height = height;
    this._pixels = new Uint8ClampedArray(width * height * 4);
  }

  getContext(type: string): object | null {
    if (type !== '2d') return null;
    return {
      // 浏览器 drawImage(源画布, dx, dy)：源画布按像素尺寸 1:1 落在目标上，超出目标的部分裁掉
      drawImage: (source: FakeCanvas, dx: number, dy: number) => {
        this._pixels.fill(0);
        const x0 = Math.max(0, dx);
        const y0 = Math.max(0, dy);
        const cw = Math.min(source.width, this.width - x0);
        const ch = Math.min(source.height, this.height - y0);
        for (let y = 0; y < ch; y++) {
          const s = y * source.width * 4;
          const d = ((y0 + y) * this.width + x0) * 4;
          this._pixels.set(source.pixels.subarray(s, s + cw * 4), d);
        }
      },
      // SensorCam 只从 (0,0) 整幅读；返回独占缓冲的 Uint8ClampedArray（与浏览器一致）
      getImageData: (sx: number, sy: number, w: number, h: number) => {
        const out = new Uint8ClampedArray(w * h * 4);
        for (let y = 0; y < h; y++) {
          const s = ((sy + y) * this.width + sx) * 4;
          out.set(this._pixels.subarray(s, s + w * 4), y * w * 4);
        }
        return { data: out };
      },
      putImageData: () => {
        throw new Error('FakeOffscreenCanvas.putImageData: 不应被调用（node 无 ImageData，编码走纯 JS 路径）');
      },
      convertToBlob: () =>
        Promise.reject(new Error('FakeOffscreenCanvas.convertToBlob: 不应被调用（node 无 ImageData，编码走纯 JS 路径）')),
    };
  }
}

/** GPUBuffer 替身：独占一份读回内容，mapAsync 立即完成。 */
export interface FakeGpuBuffer {
  size: number;
  data: ArrayBuffer;
  destroyed: boolean;
  mapAsync(): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

/** 第 renderIndex 次渲染写进 G-Buffer 深度附件的归一化深度（随序号递减 → 线性化后各不相同）。 */
export const fakeDepthAt = (renderIndex: number): number => Math.max(0.02, 0.5 - renderIndex * 0.05);

/**
 * 第 renderIndex 次渲染编码进拾取 id 平面的 pickId：低 8 位 = 渲染序号（r 通道），
 * bit16..23 = 1（b 通道，保证 id ≠ 0——0 是背景、不走 pickIdToSemantic）。
 */
export const fakePickIdAt = (renderIndex: number): number => 0x010000 | (renderIndex & 0xff);

/** 非负整数 n（0..2047）的 IEEE 754 binary16 位型（法向读回打「渲染序号」用）。 */
export function f16Bits(n: number): number {
  if (n === 0) return 0;
  const e = 31 - Math.clz32(n);
  return ((e + 15) << 10) | ((n - (1 << e)) << (10 - e));
}

/** 每次 scene.render() 的记录：渲染序号、当时相机基（ECEF 归一化坐标）、写进主画布的像素、本次调用的帧钩子数。 */
export interface FakeRender {
  index: number;
  posX: number;
  pos: [number, number, number];
  dir: [number, number, number];
  up: [number, number, number];
  pixels: Uint8Array;
  hooks: number;
}

/** 假 command encoder：只实现 SensorCam 帧钩子用到的 copyTextureToBuffer（深度 f32 / 法向 f16×4）。 */
interface FakeEncoder {
  copyTextureToBuffer(
    source: { texture: unknown },
    destination: { buffer: FakeGpuBuffer; bytesPerRow: number },
    copySize: { width: number; height: number },
  ): void;
}

export interface FakeSceneHandle {
  scene: Scene;
  canvas: FakeCanvas;
  /** G-Buffer 深度附件替身：render() 按渲染序号填 fakeDepthAt；SensorCam 的 w/h 也取自它。 */
  depthTexture: { width: number; height: number; data: Float32Array };
  /** G-Buffer 法向附件替身（exportNormal 用）；拷贝时写入该次渲染的序号。 */
  normalTexture: { width: number; height: number };
  /** 置 false 模拟「scene 尚未 initialize」：gbufferPass / 深度纹理都取不到（isReady() = false）。 */
  gbufferReady: boolean;
  camera: Camera;
  renders: FakeRender[];
  /** 与真实 PickPass 同约定的假拾取 pass。 */
  pickPass: {
    debugFullViewport: boolean;
    pendingJob: { encoded: boolean } | null;
    textureData: Uint8Array;
    debugDumpPickTexture(): Promise<{ w: number; h: number; data: Uint8Array }>;
  };
  stats: { renders: number; buffersCreated: number; pickPassCreated: number; pickDumps: number; hookCalls: number };
}

/** 采集位姿（nadir，经度偏移区分不同位姿）。 */
export function poseAtLon(lonOffsetDeg = 0, lonDeg = 114.393): SensorPose {
  return {
    lonDeg: lonDeg + lonOffsetDeg,
    latDeg: 30.5,
    heightM: 120,
    headingRad: 0,
    pitchRad: -Math.PI / 2,
    rollRad: 0,
  };
}

/**
 * 造一个 w×h 的假场景（传感器尺寸 / 主画布 / G-Buffer 三者初始一致）。
 * 之后可直接改 handle.canvas.width/height 或 handle.depthTexture 制造尺寸不一致。
 */
export function createFakeScene(w: number, h: number): FakeSceneHandle {
  const canvas = new FakeCanvas(w, h);
  const pickPass: FakeSceneHandle['pickPass'] = {
    debugFullViewport: false,
    pendingJob: null,
    textureData: new Uint8Array(w * h * 4),
    debugDumpPickTexture: async () => {
      handle.stats.pickDumps += 1;
      return { w, h, data: pickPass.textureData.slice() };
    },
  };
  const handle: FakeSceneHandle = {
    scene: null as unknown as Scene,
    canvas,
    depthTexture: { width: w, height: h, data: new Float32Array(w * h) },
    normalTexture: { width: w, height: h },
    gbufferReady: true,
    camera: new Camera(),
    renders: [],
    pickPass,
    stats: { renders: 0, buffersCreated: 0, pickPassCreated: 0, pickDumps: 0, hookCalls: 0 },
  };
  handle.camera.setView({
    destination: Cartesian3.fromDegrees(114.0, 30.0, 3000),
    orientation: { heading: 0, pitch: -Math.PI / 2, roll: 0 },
  });

  // 确定性图案由「相机位置」决定（同一位姿 → 同一画面；不同位姿 → 画面不同），
  // 像素 i、通道 j 参与混合。位姿种子取位置三个 f64 的位模式做 FNV 哈希——相距
  // 厘米级的子位姿也有不同种子，而常量位姿的多次渲染画面完全相同。
  const f64 = new Float64Array(3);
  const u32 = new Uint32Array(f64.buffer);
  const posSeed = (): number => {
    const c = handle.camera.position;
    f64[0] = c.x; f64[1] = c.y; f64[2] = c.z;
    let hsh = 0x811c9dc5;
    for (let k = 0; k < 6; k++) hsh = Math.imul(hsh ^ u32[k]!, 0x01000193) >>> 0;
    return hsh | 0;
  };
  const pattern = (seed: number, i: number, j: number): number =>
    (Math.imul(i + 1, 2654435761) ^ Math.imul(seed | 1, 0x9e3779b1) ^ (j * 53)) >>> 0 & 0xff;

  const frameHooks: Array<(encoder: FakeEncoder, target: unknown) => void> = [];

  const encoder: FakeEncoder = {
    copyTextureToBuffer(source, destination, copySize) {
      const buf = destination.buffer;
      if (source.texture === handle.depthTexture) {
        // 引擎约定：depth32float 全幅拷贝，行距 256B 对齐
        const out = new Float32Array(buf.data);
        const row = destination.bytesPerRow / 4;
        for (let y = 0; y < copySize.height; y++) {
          for (let x = 0; x < copySize.width; x++) out[y * row + x] = handle.depthTexture.data[y * w + x]!;
        }
      } else if (source.texture === handle.normalTexture) {
        // rgba16float：x 通道 = 该次渲染的序号（f16），y = 1.0，z = 0，a = 1.0
        const out = new Uint16Array(buf.data);
        const row = destination.bytesPerRow / 2;
        const stamp = f16Bits(handle.renders.length);
        for (let y = 0; y < copySize.height; y++) {
          for (let x = 0; x < copySize.width; x++) {
            const o = y * row + x * 4;
            out[o] = stamp;
            out[o + 1] = 0x3c00;
            out[o + 2] = 0;
            out[o + 3] = 0x3c00;
          }
        }
      }
    },
  };

  const scene = {
    camera: handle.camera,
    get gbufferPass() { return handle.gbufferReady ? { textures: { normal: handle.normalTexture } } : null; },
    frameHooks,
    getDepthTexture: () => (handle.gbufferReady ? handle.depthTexture : null),
    createPickPass: () => {
      handle.stats.pickPassCreated += 1;
      return pickPass;
    },
    // 挂起拾取作业（与 PickPass.pick 同约定：之后第一次 render 编码 id 平面）
    pick: async () => {
      pickPass.pendingJob = { encoded: false };
      return null;
    },
    render: () => {
      const index = handle.renders.length;
      handle.depthTexture.data.fill(fakeDepthAt(index));
      const seed = posSeed();
      const pixels = new Uint8Array(canvas.width * canvas.height * 4);
      for (let i = 0; i < pixels.length; i++) pixels[i] = pattern(seed, i >> 2, i & 3);
      canvas.pixels.set(pixels);
      // 拾取 id 平面：有未编码作业才重画，内容 = 这次渲染的序号
      if (pickPass.pendingJob && !pickPass.pendingJob.encoded) {
        const id = fakePickIdAt(index);
        for (let p = 0; p < w * h; p++) {
          pickPass.textureData[p * 4] = id & 255;
          pickPass.textureData[p * 4 + 1] = (id >> 8) & 255;
          pickPass.textureData[p * 4 + 2] = (id >> 16) & 255;
          pickPass.textureData[p * 4 + 3] = 255;
        }
        pickPass.pendingJob.encoded = true;
      }
      // 帧钩子：与引擎 Scene.render 相同，每次渲染都执行当前挂着的全部钩子
      const hooks = frameHooks.length;
      for (const hook of frameHooks.slice()) hook(encoder, {});
      handle.stats.hookCalls += hooks;
      const c = handle.camera;
      handle.renders.push({
        index,
        posX: c.position.x,
        pos: [c.position.x, c.position.y, c.position.z],
        dir: [c.direction.x, c.direction.y, c.direction.z],
        up: [c.up.x, c.up.y, c.up.z],
        pixels,
        hooks,
      });
      handle.stats.renders += 1;
    },
    context: {
      canvas,
      device: {
        createBuffer: (desc: { size: number }): FakeGpuBuffer => {
          handle.stats.buffersCreated += 1;
          return {
            size: desc.size,
            data: new ArrayBuffer(desc.size),
            destroyed: false,
            mapAsync: async () => {},
            getMappedRange() { return this.data; },
            unmap: () => {},
            destroy() { this.destroyed = true; },
          };
        },
      },
    },
  };
  handle.scene = scene as unknown as Scene;
  return handle;
}

/**
 * 安装 SensorCam 采集路径在 node 里缺的全局（GPUBufferUsage / GPUMapMode / window /
 * OffscreenCanvas）。调用方在 afterEach 里 `vi.unstubAllGlobals()` 还原。
 */
export function installSensorCamNodeGlobals(): void {
  vi.stubGlobal('GPUBufferUsage', { COPY_DST: 8, MAP_READ: 1 });
  vi.stubGlobal('GPUMapMode', { READ: 1 });
  vi.stubGlobal('window', {});
  vi.stubGlobal('OffscreenCanvas', FakeOffscreenCanvas);
}
