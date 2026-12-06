/**
 * sensorcam-motion-blur.spec.ts —— P2-17 SensorCam 运动模糊（引擎内快门窗口多子帧累积）。
 *
 * 口径（对齐 dataset-tools/motion-blur.mjs）：以名义采集时刻 t 为收片时刻的尾随窗
 * (t−T, t] 内取 K 个等间隔子位姿 t_k = t − T·k/K（k = 0..K−1，含名义时刻），各渲染一次
 * 读回 RGB，等权 1/K、f64 累加 `acc += (1/n)·v`、Math.round 落 u8。depth / seg / 内参 /
 * 位姿真值取名义位姿 t。缺省不传 motionBlur = 现有采集路径逐位不变。
 *
 * 覆盖：
 *  1. 子样本时间：偏移公式、落在 (t−T, t] 内、与离线 selectWindow 对「K/T fps 虚拟录制」
 *     的选帧结果逐值相同；
 *  2. 选项校验：非法 shutterS / samples 构造即抛 RangeError；
 *  3. Worker 侧平均 averageRgbaFrames：与离线 averageFrames 公式逐字节一致、相同帧平均
 *     为恒等、半整数 half-up、行距填充不参与、入参非法抛错；processEncodeJob /
 *     collectJobTransfers 带子样本时的行为与缺省不变；
 *  4. SensorCam 整条采集路径（假场景）：K 子样本 → 名义 1 次 + K−1 次额外渲染，位姿索取
 *     的偏移正确，输出 PNG = 各次渲染按时间升序的平均；K=1 与缺省等价（不多渲染、不求
 *     平均、timing 键集不变）；双目右目子位姿 = 左目同 k 快照沿 body-left 平移；
 *     capture(pose) 常量位姿下各子样本同位姿；
 *  5. SensorRecorder：只在名义位姿消费网格槽，子位姿经 poseAt(t + dtS) 索取，两次独立
 *     实例索取序列逐位相同；
 *  6. 90 页：?motionBlur=<shutterS>:<samples> 解析（抽出页面函数源码执行）与文本契约。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { PNG } from 'pngjs';
import {
  MOTION_BLUR_MAX_SAMPLES,
  SensorCam,
  SensorRecorder,
  cameraSensorSnapshot,
  motionBlurSubSampleOffsetS,
  resolveMotionBlurOptions,
  stereoRightEyeEcefM,
} from '../../src/sensors/SensorCam';
import type { PoseMock, SensorCam as SensorCamType, SensorFrame, SensorPose } from '../../src/sensors/SensorCam';
import {
  averageRgbaFrames,
  collectJobTransfers,
  processEncodeJob,
} from '../../src/sensors/sensorEncodeCore';
import { EARTH_SCALE } from '../../src/media/GimbalMath';
import { linearizeDepthBuffer } from '../../src/sensors/readbackCodec';
import {
  createFakeScene,
  fakeDepthAt,
  f16Bits,
  installSensorCamNodeGlobals,
  poseAtLon,
} from './sensorcamFakeScene';

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

/** 解 PNG dataURL → RGBA 字节（pngjs 独立解码）。 */
function decodeDataUrl(url: string): { w: number; h: number; data: Buffer } {
  const png = PNG.sync.read(Buffer.from(url.split(',')[1]!, 'base64'));
  return { w: png.width, h: png.height, data: png.data };
}

// ── 1. 子样本时间 ─────────────────────────────────────────────────────────────

describe('motionBlurSubSampleOffsetS（快门窗口 (t−T, t] 内的子样本时间）', () => {
  it('t_k − t = −T·k/K：K=4、T=0.1 → [0, −0.025, −0.05, −0.075]', () => {
    const offs = [0, 1, 2, 3].map((k) => motionBlurSubSampleOffsetS(0.1, 4, k));
    expect(offs[0]).toBe(0);
    expect(offs[1]).toBeCloseTo(-0.025, 15);
    expect(offs[2]).toBeCloseTo(-0.05, 15);
    expect(offs[3]).toBeCloseTo(-0.075, 15);
  });

  it('全部子样本落在尾随窗 (t−T, t] 内：偏移 ≤ 0 且 > −T；k 越大越早（严格递减）；K=1 只有名义时刻', () => {
    for (const [T, K] of [[1 / 60, 6], [0.1, 4], [0.5, 3], [2, 9]] as const) {
      const offs = Array.from({ length: K }, (_, k) => motionBlurSubSampleOffsetS(T, K, k));
      for (const o of offs) {
        expect(o).toBeLessThanOrEqual(0);
        expect(o).toBeGreaterThan(-T);
      }
      for (let k = 1; k < K; k++) expect(offs[k]!).toBeLessThan(offs[k - 1]!);
    }
    expect([motionBlurSubSampleOffsetS(0.1, 1, 0)]).toEqual([0]);
  });

  it('与离线 selectWindow 对「K/T fps 虚拟录制」的选帧逐值相同（右端点规则 = 窗口内的虚拟帧）', () => {
    // dataset-tools/motion-blur.mjs：尾随窗口选择——(t_k − T, t_k] 内的帧索引（升序）。
    // 引擎的 K 个子样本 ≡ 一段帧距 T/K 的虚拟录制里落在该窗口内的全部帧（含锚点）。
    const selectWindow = (ts: number[], anchorT: number, T: number): number[] => {
      const out: number[] = [];
      for (let i = 0; i < ts.length; i++) if (ts[i]! > anchorT - T && ts[i]! <= anchorT) out.push(i);
      return out;
    };
    for (const [T, K] of [[1 / 60, 6], [0.1, 4], [0.5, 3]] as const) {
      const t = 2.0;
      // 虚拟录制：帧距 T/K，覆盖窗口前后各多出几帧
      const ts: number[] = [];
      for (let j = -3; j <= K + 3; j++) ts.push(t - (j * T) / K);
      const inWindow = selectWindow(ts, t, T).map((i) => ts[i]!).sort((a, b) => a - b);   // 离线 ts 升序
      const engine = Array.from({ length: K }, (_, k) => t + motionBlurSubSampleOffsetS(T, K, k)).sort((a, b) => a - b);
      expect(inWindow).toHaveLength(K);
      expect(engine).toHaveLength(K);
      // 浮点：虚拟帧 t − j·T/K 与引擎 t + (−T·k/K) 是同一数学量的两种写法，差异 ≤ 1 ulp
      for (let i = 0; i < K; i++) expect(Math.abs(engine[i]! - inWindow[i]!)).toBeLessThan(1e-12);
    }
  });
});

// ── 2. 选项校验 ───────────────────────────────────────────────────────────────

describe('resolveMotionBlurOptions（构造即校验，不静默降级）', () => {
  it('undefined → null（关闭）；合法 → 只含两个数值的副本', () => {
    expect(resolveMotionBlurOptions(undefined)).toBeNull();
    const out = resolveMotionBlurOptions({ shutterS: 1 / 60, samples: 6 });
    expect(out).toEqual({ shutterS: 1 / 60, samples: 6 });
    expect(out).not.toBe(undefined);
    expect(Object.keys(out!).sort()).toEqual(['samples', 'shutterS']);
  });

  it('shutterS 非有限正数 → RangeError（0 / 负 / NaN / Infinity）', () => {
    for (const shutterS of [0, -1, NaN, Infinity, -Infinity]) {
      expect(() => resolveMotionBlurOptions({ shutterS, samples: 4 })).toThrow(RangeError);
      expect(() => resolveMotionBlurOptions({ shutterS, samples: 4 })).toThrow(/shutterS/);
    }
  });

  it('samples 非整数或 < 1 → RangeError（0 / 负 / 小数 / NaN）', () => {
    for (const samples of [0, -1, 1.5, NaN, Infinity]) {
      expect(() => resolveMotionBlurOptions({ shutterS: 0.0167, samples })).toThrow(RangeError);
      expect(() => resolveMotionBlurOptions({ shutterS: 0.0167, samples })).toThrow(/samples/);
    }
  });

  it('samples 上限 64：64 合法；65 / 600 超限在解析时抛清晰 RangeError（不静默钳制到 64）', () => {
    expect(MOTION_BLUR_MAX_SAMPLES).toBe(64);
    expect(resolveMotionBlurOptions({ shutterS: 0.0167, samples: MOTION_BLUR_MAX_SAMPLES }))
      .toEqual({ shutterS: 0.0167, samples: 64 });
    for (const samples of [65, 600, 1e6]) {
      expect(() => resolveMotionBlurOptions({ shutterS: 0.0167, samples })).toThrow(RangeError);
      expect(() => resolveMotionBlurOptions({ shutterS: 0.0167, samples })).toThrow(/须为 1\.\.64 的整数/);
    }
  });
});

// ── 3. Worker 侧平均 ──────────────────────────────────────────────────────────

/** 离线 motion-blur.mjs averageFrames 的同款公式（f64 累加 `acc += w·v`，Math.round），逐通道。 */
function offlineAverage(bufs: Uint8Array[], n: number): Uint8Array {
  const acc = new Float64Array(n);
  const wt = 1 / bufs.length;
  for (const b of bufs) for (let i = 0; i < n; i++) acc[i] += wt * b[i]!;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.round(acc[i]!);
  return out;
}

/** 确定性伪随机 RGBA 帧（可选 256B 行距，行尾填 0xA5 哨兵）。 */
function makeFrame(w: number, h: number, seed: number, bytesPerRow = w * 4): ArrayBuffer {
  const out = new Uint8Array(bytesPerRow * h);
  out.fill(0xa5);
  let s = seed >>> 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w * 4; x++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      out[y * bytesPerRow + x] = s >>> 24;
    }
  }
  return out.buffer;
}

describe('averageRgbaFrames（口径 = motion-blur.mjs averageFrames）', () => {
  it.each([1, 2, 3, 4, 6, 7, 8, 16])('n=%i 帧随机数据：与离线公式逐字节一致（紧凑行距）', (n) => {
    const w = 13, h = 5;
    const bufs = Array.from({ length: n }, (_, k) => makeFrame(w, h, 100 + k));
    const out = new Uint8Array(averageRgbaFrames(bufs, w, h, w * 4));
    const ref = offlineAverage(bufs.map((b) => new Uint8Array(b)), w * h * 4);
    expect(Buffer.compare(Buffer.from(out), Buffer.from(ref))).toBe(0);
  });

  it('半整数 tie 与离线 Math.round（half-up）一致，覆盖每个余数分支与边界值 0 / 255，并有独立算术核对', () => {
    // 逐像素构造：S mod n 的每一种余数 × 通道取值 {0, 128, 255}
    for (const n of [1, 2, 4, 8, 16]) {
      const pixels: number[][] = [];
      for (let base = 0; base <= 255; base += 51) {
        for (let r = 0; r < n; r++) {
          // n 帧取 base，再让其中一帧 +r → 像素和 S = n·base + r，覆盖 round(S/n) 的所有余数分支
          pixels.push(Array.from({ length: n }, (_, k) => Math.min(255, base + (k === 0 ? r : 0))));
        }
      }
      const w = pixels.length, h = 1;
      // 每帧：第 p 像素的 4 个通道都用 pixels[p][k]
      const frames = Array.from({ length: n }, (_, k) => {
        const u8 = new Uint8Array(w * 4);
        for (let p = 0; p < w; p++) for (let c = 0; c < 4; c++) u8[p * 4 + c] = pixels[p]![k]!;
        return u8.buffer;
      });
      const out = new Uint8Array(averageRgbaFrames(frames, w, h, w * 4));
      const ref = offlineAverage(frames.map((f) => new Uint8Array(f)), w * 4);
      expect(Buffer.compare(Buffer.from(out), Buffer.from(ref))).toBe(0);
      for (let p = 0; p < w; p++) {
        const S = pixels[p]!.reduce((a, b) => a + b, 0);
        expect(out[p * 4]).toBe(Math.round(S / n));     // 独立算术核对（不是只和另一个实现对拍）
      }
    }
  });

  it('带 256B 行距（行尾 0xA5 填充不参与平均）；末行可不含行尾填充', () => {
    const w = 17, h = 9;
    const bpr = 256;                      // 17×4 = 68 → 对齐到 256
    const bufs = Array.from({ length: 4 }, (_, k) => makeFrame(w, h, 7 + k, bpr));
    const withPad = new Uint8Array(averageRgbaFrames(bufs, w, h, bpr));
    // 手工剥行距后按离线公式算
    const tight = bufs.map((b) => {
      const src = new Uint8Array(b);
      const t = new Uint8Array(w * h * 4);
      for (let y = 0; y < h; y++) t.set(src.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
      return t;
    });
    expect(Buffer.compare(Buffer.from(withPad), Buffer.from(offlineAverage(tight, w * h * 4)))).toBe(0);
    // 末行截掉填充同样合法（getImageData 读回即紧凑）
    const trimmed = bufs.map((b) => b.slice(0, bpr * (h - 1) + w * 4));
    expect(Buffer.compare(Buffer.from(new Uint8Array(averageRgbaFrames(trimmed, w, h, bpr))), Buffer.from(withPad))).toBe(0);
  });

  it.each([1, 2, 3, 5, 6])('n=%i 帧完全相同 → 输出与输入逐字节相同（平均不改变无运动画面）', (n) => {
    const w = 64, h = 33;
    const f = makeFrame(w, h, 999);
    const out = new Uint8Array(averageRgbaFrames(Array.from({ length: n }, () => f.slice(0)), w, h, w * 4));
    expect(Buffer.compare(Buffer.from(out), Buffer.from(new Uint8Array(f)))).toBe(0);
  });

  it('半整数 half-up：[1, 2] 两帧 → 2（与离线 Math.round 一致，非银行家舍入）', () => {
    const a = new Uint8Array([1, 1, 1, 255]);
    const b = new Uint8Array([2, 2, 2, 255]);
    const out = new Uint8Array(averageRgbaFrames([a.buffer, b.buffer], 1, 1, 4));
    expect(Array.from(out)).toEqual([2, 2, 2, 255]);
    // [1,1,1,2] 四帧 → 1.25 → 1
    const out4 = new Uint8Array(averageRgbaFrames([a.buffer, a.buffer.slice(0), a.buffer.slice(0), b.buffer], 1, 1, 4));
    expect(Array.from(out4)).toEqual([1, 1, 1, 255]);
  });

  it('入参非法抛错：空数组 / 帧长不足 / 尺寸或行距非法', () => {
    const f = makeFrame(4, 3, 1);
    expect(() => averageRgbaFrames([], 4, 3, 16)).toThrow(/空 bufs/);
    expect(() => averageRgbaFrames([f, f.slice(0, 10)], 4, 3, 16)).toThrow(/长度 10/);
    expect(() => averageRgbaFrames([f], 0, 3, 16)).toThrow(/尺寸非法/);
    expect(() => averageRgbaFrames([f], 4, 3, 8)).toThrow(/尺寸非法/);
  });

  it('processEncodeJob 带 motionBlurSamples：PNG 解码 = 子样本 + 名义帧的平均；缺省不带时 rgbAccumulate=0 且 PNG 不变', async () => {
    const w = 11, h = 6;
    const oldest = makeFrame(w, h, 11);
    const middle = makeFrame(w, h, 12);
    const nominal = makeFrame(w, h, 13);     // 最新 = 名义样本 = rgb.buffer
    const blurred = await processEncodeJob({
      width: w, height: h,
      rgb: { buffer: nominal.slice(0), bytesPerRow: w * 4, motionBlurSamples: [oldest.slice(0), middle.slice(0)] },
    });
    const dec = decodeDataUrl(blurred.result.rgbDataUrl!);
    expect(dec.w).toBe(w);
    expect(Buffer.compare(dec.data, Buffer.from(offlineAverage(
      [new Uint8Array(oldest), new Uint8Array(middle), new Uint8Array(nominal)], w * h * 4)))).toBe(0);
    expect(blurred.result.timing.rgbAccumulate).toBeGreaterThanOrEqual(0);

    const plain = await processEncodeJob({ width: w, height: h, rgb: { buffer: nominal.slice(0), bytesPerRow: w * 4 } });
    const plainUndef = await processEncodeJob({
      width: w, height: h, rgb: { buffer: nominal.slice(0), bytesPerRow: w * 4, motionBlurSamples: undefined },
    });
    expect(plain.result.timing.rgbAccumulate).toBe(0);
    expect(plain.result.rgbDataUrl).toBe(plainUndef.result.rgbDataUrl);
    expect(Buffer.compare(decodeDataUrl(plain.result.rgbDataUrl!).data, Buffer.from(new Uint8Array(nominal)))).toBe(0);

    // transfer 列表含全部子样本缓冲（零拷贝移交 Worker）
    const a = makeFrame(w, h, 1), b = makeFrame(w, h, 2);
    const transfers = collectJobTransfers({
      width: w, height: h,
      rgb: { buffer: nominal, bytesPerRow: w * 4, motionBlurSamples: [a, b] },
      rightRgb: { buffer: middle, bytesPerRow: w * 4, motionBlurSamples: [oldest] },
    });
    expect(transfers).toEqual([nominal, a, b, middle, oldest]);
  });
});

// ── 4. SensorCam 整条采集路径（假场景）────────────────────────────────────────

const W = 12, H = 8;

function makeCam(opts: {
  motionBlur?: { shutterS: number; samples: number };
  stereo?: { baselineM: number };
  exportNormal?: boolean;
  pickIdToSemantic?: (id: number) => number;
} = {}) {
  const handle = createFakeScene(W, H);
  const cam = new SensorCam(handle.scene, {
    fovYDeg: 45, width: W, height: H, nearM: 1, farM: 2000,
    ...(opts.motionBlur ? { motionBlur: opts.motionBlur } : {}),
    ...(opts.stereo ? { stereo: opts.stereo } : {}),
    ...(opts.exportNormal ? { exportNormal: true } : {}),
    ...(opts.pickIdToSemantic ? { pickIdToSemantic: opts.pickIdToSemantic } : {}),
  });
  return { handle, cam };
}

/** 按时间升序（最旧在前）取各次渲染的像素：名义 = renders[0]，子样本 k = renders[k]。 */
function pixelsAscendingTime(renders: Array<{ pixels: Uint8Array }>): Uint8Array[] {
  return [...renders].reverse().map((r) => r.pixels);
}

describe('SensorCam 运动模糊采集（假场景整条路径）', () => {
  it('K=4：名义位姿无参索取 1 次 + 子位姿按 −T·k/K 索取 3 次；共渲染 4 次；输出 PNG = 4 次渲染按时间升序的平均', async () => {
    installSensorCamNodeGlobals();
    const T = 0.1;
    const { handle, cam } = makeCam({ motionBlur: { shutterS: T, samples: 4 } });
    expect(cam.motionBlur).toEqual({ shutterS: T, samples: 4 });
    const offsets: Array<number | undefined> = [];
    const frame = await cam.captureDeferred((dtS) => {
      offsets.push(dtS);
      return { pose: poseAtLon(dtS === undefined ? 0 : dtS * 1000), tCaptureSim: 2 };
    });
    expect(offsets).toHaveLength(4);
    expect(offsets[0]).toBeUndefined();                       // 名义：无参
    expect(offsets[1]).toBeCloseTo(-0.025, 15);
    expect(offsets[2]).toBeCloseTo(-0.05, 15);
    expect(offsets[3]).toBeCloseTo(-0.075, 15);

    expect(handle.stats.renders).toBe(4);
    const dec = decodeDataUrl(frame.rgb);
    expect(dec.w).toBe(W);
    expect(dec.h).toBe(H);
    const ref = offlineAverage(pixelsAscendingTime(handle.renders), W * H * 4);
    expect(Buffer.compare(dec.data, Buffer.from(ref))).toBe(0);
    // 平均结果确实不同于名义帧（子样本画面不同 → 有模糊效果）
    expect(Buffer.compare(dec.data, Buffer.from(handle.renders[0]!.pixels))).not.toBe(0);

    // 帧的其余通道 / 真值取名义位姿；timing 出现运动模糊键
    expect(frame.meta.tCaptureSim).toBe(2);
    expect(frame.width).toBe(W);
    expect(frame.depth.length).toBe(W * H);
    expect(frame.timing!.motionBlurRender).toBeGreaterThanOrEqual(0);
    expect(frame.timing!.motionBlurReadback).toBeGreaterThanOrEqual(0);
    expect(frame.timing!.rgbAccumulate).toBeGreaterThanOrEqual(0);
    expect(handle.scene.frameHooks).toHaveLength(0);
    cam.dispose();
  });

  it('K=1：与关闭等价——snapPose 只无参索取 1 次、只渲染 1 次、输出 = 名义帧原样、timing 无运动模糊键', async () => {
    installSensorCamNodeGlobals();
    const calls: Array<number | undefined> = [];
    const { handle, cam } = makeCam({ motionBlur: { shutterS: 1e-6, samples: 1 } });
    const frame = await cam.captureDeferred((dtS) => { calls.push(dtS); return { pose: poseAtLon(), tCaptureSim: 0 }; });
    expect(calls).toEqual([undefined]);
    expect(handle.stats.renders).toBe(1);
    const dec = decodeDataUrl(frame.rgb);
    expect(Buffer.compare(dec.data, Buffer.from(handle.renders[0]!.pixels))).toBe(0);
    expect(Object.keys(frame.timing!).sort()).toEqual([
      'base64', 'bufferCopy', 'depthLinearize', 'gpuWait', 'render', 'rgbEncode', 'rgbReadback',
      'segDecode', 'workerTotal', 'workerWall',
    ]);
    cam.dispose();
  });

  it('缺省（不传 motionBlur）：snapPose 只无参索取 1 次、只渲染 1 次（选项不生效）', async () => {
    installSensorCamNodeGlobals();
    const calls: Array<number | undefined> = [];
    const { handle, cam } = makeCam();
    expect(cam.motionBlur).toBeNull();
    await cam.captureDeferred((dtS) => { calls.push(dtS); return { pose: poseAtLon(), tCaptureSim: 0 }; });
    expect(calls).toEqual([undefined]);
    expect(handle.stats.renders).toBe(1);
    cam.dispose();
  });

  it('capture(pose, t) 常量位姿 + K=3：三个子样本同位姿，输出与单次渲染逐字节相同', async () => {
    installSensorCamNodeGlobals();
    const { handle, cam } = makeCam({ motionBlur: { shutterS: 0.05, samples: 3 } });
    const frame = await cam.capture(poseAtLon(), 1);
    expect(handle.stats.renders).toBe(3);
    expect(Buffer.compare(decodeDataUrl(frame.rgb).data, Buffer.from(handle.renders[0]!.pixels))).toBe(0);
    cam.dispose();
  });

  it('双目 + K=3：左目 1+2 次、右目 1+2 次渲染；右目每个子位姿 = 左目同 k 快照沿 body-left 反向平移 baseline', async () => {
    installSensorCamNodeGlobals();
    const B = 0.12;
    const { handle, cam } = makeCam({ motionBlur: { shutterS: 0.05, samples: 3 }, stereo: { baselineM: B } });
    const frame = await cam.captureDeferred(() => ({ pose: poseAtLon(), tCaptureSim: 0 }));
    // 渲染顺序：左名义(0) 左子1(1) 左子2(2) → 右名义(3) 右子1(4) 右子2(5)
    expect(handle.stats.renders).toBe(6);
    const r = handle.renders;
    const toCam = (x: { pos: [number, number, number]; dir: [number, number, number]; up: [number, number, number] }) =>
      cameraSensorSnapshot({
        position: { x: x.pos[0]!, y: x.pos[1]!, z: x.pos[2]! },
        direction: { x: x.dir[0]!, y: x.dir[1]!, z: x.dir[2]! },
        up: { x: x.up[0]!, y: x.up[1]!, z: x.up[2]! },
      });
    for (const [leftIdx, rightIdx] of [[0, 3], [1, 4], [2, 5]]) {
      const left = toCam(r[leftIdx]!);
      const expected = stereoRightEyeEcefM(left.camPosEcefM, left.camQuat, B).map((v) => v / EARTH_SCALE);
      const got = r[rightIdx]!.pos;
      expect(Math.hypot(got[0]! - expected[0]!, got[1]! - expected[1]!, got[2]! - expected[2]!) * EARTH_SCALE)
        .toBeLessThan(1e-6);                           // < 1 μm：光心平移正确
      expect(Math.hypot(got[0]! - r[leftIdx]!.pos[0]!, got[1]! - r[leftIdx]!.pos[1]!, got[2]! - r[leftIdx]!.pos[2]!) * EARTH_SCALE)
        .toBeCloseTo(B, 6);                            // 距左目同 k 子样本恰为 baseline
    }
    // 右目光轴 / 画面上方向与左目相同（平行光轴：同姿态、仅光心平移；方向随测地点
    // 的局部 ENU 变化，量级 = baseline / 地球半径 ≈ 2e-8）
    for (const [leftIdx, rightIdx] of [[0, 3], [1, 4], [2, 5]]) {
      expect(Math.hypot(
        r[rightIdx]!.dir[0]! - r[leftIdx]!.dir[0]!,
        r[rightIdx]!.dir[1]! - r[leftIdx]!.dir[1]!,
        r[rightIdx]!.dir[2]! - r[leftIdx]!.dir[2]!,
      )).toBeLessThan(1e-6);
      expect(Math.hypot(
        r[rightIdx]!.up[0]! - r[leftIdx]!.up[0]!,
        r[rightIdx]!.up[1]! - r[leftIdx]!.up[1]!,
        r[rightIdx]!.up[2]! - r[leftIdx]!.up[2]!,
      )).toBeLessThan(1e-6);
    }
    // 两眼各自的平均：左 = renders[2,1,0]，右 = renders[5,4,3]
    expect(Buffer.compare(decodeDataUrl(frame.rgb).data,
      Buffer.from(offlineAverage(pixelsAscendingTime(r.slice(0, 3)), W * H * 4)))).toBe(0);
    expect(Buffer.compare(decodeDataUrl(frame.stereo!.rightRgb).data,
      Buffer.from(offlineAverage(pixelsAscendingTime(r.slice(3, 6)), W * H * 4)))).toBe(0);
    expect(frame.stereo!.baselineM).toBe(B);
    cam.dispose();
  });

  it('双目 + 运动模糊、航向随 dtS 变化（偏航 2 rad/s、斜视 pitch=−60°）：每个 k 左右光轴平行（< 1e-6°）且间距 = baseline', async () => {
    // G1 回归：修复前右目子样本位姿是 `{ ...左目名义 pose, posEcefM }`——位置取同 k 子样本、
    // 朝向却取名义时刻 → 机头在转时右目子样本光轴与左目同 k 差 ~1°（航向恒定的场景看不出）。
    installSensorCamNodeGlobals();
    // 基线取小值：平行光轴在球面上的几何上限 ≈ b / R⊕（0.02 m → 1.8e-7°），远低于 1e-6° 阈值
    const B = 0.02;
    const T = 0.05, K = 3, yawRate = 2.0;
    const { handle, cam } = makeCam({ motionBlur: { shutterS: T, samples: K }, stereo: { baselineM: B } });
    await cam.captureDeferred((dtS) => {
      const t = dtS ?? 0;
      return { pose: { ...poseAtLon(t * 1000), headingRad: yawRate * t, pitchRad: -Math.PI / 3 }, tCaptureSim: 0 };
    });
    // 渲染顺序：左名义(0) 左子1(1) 左子2(2) → 右名义(3) 右子1(4) 右子2(5)
    expect(handle.stats.renders).toBe(6);
    const r = handle.renders;
    const dot = (a: [number, number, number], b: [number, number, number]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const angleDeg = (a: [number, number, number], b: [number, number, number]) =>
      Math.acos(Math.min(1, Math.max(-1, dot(a, b)))) * 180 / Math.PI;
    const distM = (a: [number, number, number], b: [number, number, number]) =>
      Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * EARTH_SCALE;
    for (const [l, rt] of [[0, 3], [1, 4], [2, 5]]) {
      // 左右同 k：光轴 / 画面上方向平行
      expect(angleDeg(r[l]!.dir, r[rt]!.dir)).toBeLessThan(1e-6);
      expect(angleDeg(r[l]!.up, r[rt]!.up)).toBeLessThan(1e-6);
      // 光心间距恰为基线
      expect(Math.abs(distM(r[l]!.pos, r[rt]!.pos) - B)).toBeLessThan(1e-6);
      // 右目子样本跟着左目同 k 子样本转，而不是停在名义朝向
      expect(Math.abs(angleDeg(r[rt]!.dir, r[0]!.dir) - angleDeg(r[l]!.dir, r[0]!.dir))).toBeLessThan(1e-6);
    }
    // 有效性：子样本确实在转（左目子 1 / 子 2 相对名义的 3D 夹角递增，斜视下 < 航向差本身）
    const a1 = angleDeg(r[1]!.dir, r[0]!.dir);
    const a2 = angleDeg(r[2]!.dir, r[0]!.dir);
    expect(a1).toBeGreaterThan(0.5);
    expect(a2).toBeGreaterThan(1.5);
    cam.dispose();
  });

  it('depth / seg / normal 取名义位姿那一帧：陷阱假场景下与关闭模糊逐字节相同；rgb = 子样本时间升序平均且 ≠ 名义帧', async () => {
    // 假场景的深度 / 拾取 / 法向读回都带「该次渲染的序号」，且 render 真调帧钩子——
    // 若 SensorCam 没在名义渲染后摘钩子（子样本渲染时再拷一次）、或拾取平面被子样本重画，
    // 这里的 depth / seg / normal 就会带上子样本的序号（1..3）而与关闭模糊（序号 0）不同。
    installSensorCamNodeGlobals();
    const T = 0.1, K = 4;
    const sem = (id: number): number => id - 0x010000;   // pickId 的 r 通道 = 编码该拾取平面的渲染序号
    // 参照：同一位姿、关闭模糊（名义渲染序号 0）
    const off = makeCam({ exportNormal: true, pickIdToSemantic: sem });
    const offFrame = await off.cam.captureDeferred(() => ({ pose: poseAtLon(), tCaptureSim: 0 }));
    off.cam.dispose();

    const { handle, cam } = makeCam({ exportNormal: true, pickIdToSemantic: sem, motionBlur: { shutterS: T, samples: K } });
    const frame = await cam.captureDeferred((dtS) => ({ pose: poseAtLon((dtS ?? 0) * 1000), tCaptureSim: 0 }));
    cam.dispose();

    // depth / normal / seg：等于名义帧（= 关闭模糊那次，序号 0 的读回）——内容断言在前
    expect(handle.stats.renders).toBe(K);
    expect(Buffer.compare(Buffer.from(new Uint8Array(frame.depth.buffer)), Buffer.from(new Uint8Array(offFrame.depth.buffer)))).toBe(0);
    expect(Buffer.compare(Buffer.from(new Uint8Array(frame.normal!.buffer)), Buffer.from(new Uint8Array(offFrame.normal!.buffer)))).toBe(0);
    expect(frame.normal![0]).toBe(0);                 // 名义渲染序号 0（若取到子样本会是 1..3）
    expect(Buffer.compare(Buffer.from(frame.seg), Buffer.from(offFrame.seg))).toBe(0);
    expect(frame.segIds.every((v, i) => v === offFrame.segIds[i])).toBe(true);
    expect(frame.segIds[0]).toBe(0);
    expect(frame.encodedUris?.normalUri).toBe(offFrame.encodedUris?.normalUri);
    expect(JSON.stringify(frame.meta)).toBe(JSON.stringify(offFrame.meta));
    // 结构：名义渲染（序号 0）执行了 depth + normal 两个帧钩子；子样本渲染（序号 1..3）时钩子已被摘掉
    expect(handle.renders.map((r) => r.hooks)).toEqual([2, 0, 0, 0]);

    // rgb = 各次渲染按时间升序的等权平均，且 ≠ 名义帧
    const dec = decodeDataUrl(frame.rgb);
    expect(Buffer.compare(dec.data, Buffer.from(offlineAverage(pixelsAscendingTime(handle.renders), W * H * 4)))).toBe(0);
    expect(Buffer.compare(dec.data, Buffer.from(handle.renders[0]!.pixels))).not.toBe(0);

    // 陷阱有效（否则上面的「相等」没有分辨力）：
    //  a) 深度：名义 0.5 与子样本会写的 0.35 线性化后不同，且帧深度确为名义值
    const nearNorm = frame.meta.nearM / EARTH_SCALE;
    const farNorm = frame.meta.farM / EARTH_SCALE;
    const bpr = Math.ceil((W * 4) / 256) * 256;
    const lin = (d: number): number => {
      const b = new ArrayBuffer(bpr * H);
      new Float32Array(b).fill(d);
      return linearizeDepthBuffer(new Uint8Array(b), W, H, bpr, nearNorm, farNorm)[0]!;
    };
    expect(lin(fakeDepthAt(0))).not.toBe(lin(fakeDepthAt(3)));
    expect(frame.depth[0]).toBe(lin(fakeDepthAt(0)));
    //  b) 法向：序号 0 与序号 3 的 f16 位型不同
    expect(f16Bits(0)).not.toBe(f16Bits(3));
    //  c) 拾取平面：只要之后还有渲染，平面就会被重画成那次渲染的序号——帧里的 seg 仍是 0
    //     只能是因为 SensorCam 只在名义渲染前请求拾取
    void handle.scene.pick(0, 0);
    handle.scene.render();                            // 第 5 次渲染（序号 4）
    const dump = await handle.pickPass.debugDumpPickTexture();
    // pickId = 0x01 << 16 | 4（24bit id 的低 3 字节按 r/g/b 存放）
    expect(Array.from(dump.data.subarray(0, 4))).toEqual([4, 0, 1, 255]);
    expect(handle.stats.hookCalls).toBe(2);
  });

  it('samples > 1 但环境无 OffscreenCanvas → 构造即抛错（不静默退化为不模糊）', () => {
    // 不装 OffscreenCanvas stub
    const handle = createFakeScene(W, H);
    expect(() => new SensorCam(handle.scene, {
      fovYDeg: 45, width: W, height: H, nearM: 1, farM: 2000, motionBlur: { shutterS: 0.0167, samples: 4 },
    })).toThrow(/OffscreenCanvas/);
  });

  it('构造即校验：非法 motionBlur 让 new SensorCam 抛 RangeError', () => {
    installSensorCamNodeGlobals();
    const handle = createFakeScene(W, H);
    expect(() => new SensorCam(handle.scene, {
      fovYDeg: 45, width: W, height: H, nearM: 1, farM: 2000, motionBlur: { shutterS: 0, samples: 4 },
    })).toThrow(RangeError);
    expect(() => new SensorCam(handle.scene, {
      fovYDeg: 45, width: W, height: H, nearM: 1, farM: 2000, motionBlur: { shutterS: 0.0167, samples: 0 },
    })).toThrow(RangeError);
    // 超限同样在构造即失败：`0.0167:600` 不会真的在同步块里做 599 次整幅读回
    expect(() => new SensorCam(handle.scene, {
      fovYDeg: 45, width: W, height: H, nearM: 1, farM: 2000, motionBlur: { shutterS: 0.0167, samples: 600 },
    })).toThrow(/须为 1\.\.64 的整数/);
  });
});

// ── 5. SensorRecorder ─────────────────────────────────────────────────────────

function makeFakeTimers() {
  const pending: Array<{ fn: () => void; ms: number; cleared: boolean }> = [];
  return {
    pending,
    timers: {
      set: (fn: () => void, ms: number) => {
        const entry = { fn, ms, cleared: false };
        pending.push(entry);
        return entry;
      },
      clear: (h: unknown) => { (h as { cleared: boolean }).cleared = true; },
    },
  };
}

const tickOf = (rec: SensorRecorder) =>
  (rec as unknown as { _tick(): Promise<void> })._tick.bind(rec)();

/** 模拟真实 SensorCam 的索取方式：名义无参 + 子位姿按 −T·k/K 带偏移；返回名义位姿那次的帧。 */
function makeBlurAwareCam(T: number, K: number): { cam: SensorCamType } {
  const cam = {
    captureDeferred: async (snapPose: (dtS?: number) => { pose: SensorPose; tCaptureSim: number }) => {
      let nominal: SensorFrame | null = null;
      for (let k = 0; k < K; k++) {
        const s = k === 0 ? snapPose() : snapPose(-(T * k) / K);
        // 帧真值取名义位姿那次（与真实 SensorCam 一致：子样本只参与 RGB 平均）
        if (k === 0) nominal = makeTinyFrame(s.tCaptureSim);
      }
      return nominal!;
    },
  } as unknown as SensorCamType;
  return { cam };
}

describe('SensorRecorder + 运动模糊位姿索取', () => {
  it('grid 时钟：每帧 poseAt 收到 [t, t−T/K, …, t−T(K−1)/K]；只有名义位姿消费网格槽并作为帧真值', async () => {
    const T = 0.1, K = 3;
    const poseArgs: number[] = [];
    const { cam } = makeBlurAwareCam(T, K);
    const rec = new SensorRecorder(cam, {
      hz: 5, scenarioId: 's', episodeId: 'e', timers: makeFakeTimers().timers, clockMode: 'grid',
      poseAt: (t) => { poseArgs.push(t); return poseMock(t); },
    });
    rec.start();
    await tickOf(rec);
    expect(poseArgs).toHaveLength(K);
    expect(poseArgs[0]).toBe(0);                                  // 名义：网格槽 0
    expect(poseArgs[1]).toBeCloseTo(-T / K, 15);
    expect(poseArgs[2]).toBeCloseTo(-2 * T / K, 15);
    expect(rec.status().tSim).toBe(1 / 5);                        // 只消费 1 个网格槽

    await tickOf(rec);
    expect(poseArgs.slice(K)).toHaveLength(K);
    expect(poseArgs[K]).toBe(1 / 5);                              // 名义：网格槽 1
    expect(poseArgs[K + 1]).toBeCloseTo(1 / 5 - T / K, 15);
    expect(poseArgs[K + 2]).toBeCloseTo(1 / 5 - 2 * T / K, 15);

    const { frames } = await rec.stop();
    expect(frames.map((f) => f.step_index)).toEqual([0, 1]);
    expect(frames.map((f) => f.sim_time_s)).toEqual([0, 1 / 5]);
    // 帧记录的指令 / 真值来自名义位姿那次 poseAt(t)（pos_enu.x 记录传入的 t）
    expect(frames[0]!.action.pos_enu[0]).toBe(0);
    expect(frames[1]!.action.pos_enu[0]).toBe(1 / 5);
    expect(rec.status().failedFrames).toBe(0);
  });

  it('两次独立 recorder 实例索取的子位姿时刻序列逐位相同（确定性）', async () => {
    const T = 1 / 60, K = 4;
    const run = async () => {
      const poseArgs: number[] = [];
      const { cam } = makeBlurAwareCam(T, K);
      const rec = new SensorRecorder(cam, {
        hz: 20, scenarioId: 's', episodeId: 'e', timers: makeFakeTimers().timers, clockMode: 'grid', poseAt: (t) => { poseArgs.push(t); return poseMock(t); },
      });
      rec.start();
      for (let i = 0; i < 3; i++) await tickOf(rec);
      await rec.stop();
      return poseArgs;
    };
    const a = await run();
    const b = await run();
    expect(a).toHaveLength(3 * K);
    expect(a).toEqual(b);
    a.forEach((t, i) => expect(b[i]).toBe(t));
  });

  it('缺省（不传 motionBlur 的 cam 不索取子位姿）：poseAt 每帧只收到名义 t（既有契约不变）', async () => {
    const poseArgs: number[] = [];
    const cam = {
      captureDeferred: async (snapPose: (dtS?: number) => { pose: SensorPose; tCaptureSim: number }) => {
        const s = snapPose();
        return makeTinyFrame(s.tCaptureSim);
      },
    } as unknown as SensorCamType;
    const rec = new SensorRecorder(cam, {
      hz: 5, scenarioId: 's', episodeId: 'e', timers: makeFakeTimers().timers, clockMode: 'grid', poseAt: (t) => { poseArgs.push(t); return poseMock(t); },
    });
    rec.start();
    await tickOf(rec);
    expect(poseArgs).toEqual([0]);
    await rec.stop();
  });
});

function makeTinyFrame(t: number): SensorFrame {
  return {
    width: 2, height: 1, rgb: 'data:image/png;base64,T', depth: new Float32Array(2), seg: new Uint8Array(8), segIds: new Uint32Array(2),
    meta: {
      intrinsics: { fx: 1, fy: 1, cx: 1, cy: 0.5 }, hfovDeg: 90, tCaptureSim: t,
      camPosEcefM: [0, 0, 0], camQuat: [1, 0, 0, 0], nearM: 1, farM: 1000,
      requestedNearM: 1, requestedFarM: 1000, fovYDeg: 45, width: 2, height: 1,
    },
    timing: {},
  };
}

/** poseAt 的 mock：把传入的 t 记进 pos_enu.x（帧记录据此反映「取的是哪个时刻的位姿」）。 */
function poseMock(t: number): PoseMock {
  return {
    pose: poseAtLon(t * 1e-4),
    targetEnu: [500, 0, -120],
    setpoint: { vx: 8, vy: 0, vz: 0, yawRate: 0 },
    velEnu: [8, 0, 0],
    posEnu: [t, 0, 120],
  };
}

// ── 6. 90 页 ──────────────────────────────────────────────────────────────────

const PAGE = readFileSync(join(__dirname, '../../public/examples/90_sensorCam.html'), 'utf8');

/** 从页面源码抽出一个顶层函数的完整源码（花括号计数；同 sensorcam-page-tile-signal.spec.ts）。 */
function extractFunction(src: string, name: string): string {
  const start = src.indexOf(`function ${name}(`);
  if (start < 0) throw new Error(`页面里未找到 function ${name}(`);
  const bodyStart = src.indexOf('{', start);
  let depth = 0;
  for (let i = bodyStart; i < src.length; i++) {
    const ch = src[i];
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return src.slice(start, i + 1);
    }
  }
  throw new Error(`function ${name} 未闭合`);
}

describe('90 页 ?motionBlur=<shutterS>:<samples>（P2-17）', () => {
  it('行为：parseMotionBlurParam（抽出页面源码执行）合法值解析、非法值抛错（不静默降级为关）', () => {
    // eslint-disable-next-line @typescript-eslint/no-implied-eval -- 被测对象就是页面里的这段源码
    const parse = new Function(`${extractFunction(PAGE, 'parseMotionBlurParam')}; return parseMotionBlurParam;`)() as (raw: string, maxSamples?: number) => { shutterS: number; samples: number };
    expect(parse('0.0167:6')).toEqual({ shutterS: 0.0167, samples: 6 });
    expect(parse('0.1:4')).toEqual({ shutterS: 0.1, samples: 4 });
    expect(parse('1e-3:1')).toEqual({ shutterS: 1e-3, samples: 1 });
    expect(() => parse('0.0167')).toThrow(/格式须为 <shutterS>:<samples>/);
    expect(() => parse('')).toThrow(/格式须为 <shutterS>:<samples>/);
    expect(() => parse('0:4')).toThrow(/shutterS 须为有限正数/);
    expect(() => parse('-0.01:4')).toThrow(/shutterS 须为有限正数/);
    expect(() => parse('abc:4')).toThrow(/shutterS 须为有限正数/);
    expect(() => parse('0.0167:2.5')).toThrow(/samples 须为 ≥1 的整数/);
    expect(() => parse('0.0167:0')).toThrow(/samples 须为 ≥1 的整数/);
    expect(() => parse('0.0167:x')).toThrow(/samples 须为 ≥1 的整数/);
    // 上限由页面传入（引擎的 MOTION_BLUR_MAX_SAMPLES）：超限在解析步就抛，不等建相机才报错
    expect(parse('0.0167:64', 64)).toEqual({ shutterS: 0.0167, samples: 64 });
    expect(() => parse('0.0167:65', 64)).toThrow(/samples 须为 ≥1 的整数且 ≤ 64/);
    expect(() => parse('0.0167:600', 64)).toThrow(/≤ 64/);
    expect(parse('0.0167:600'), '不传上限 = 只查下限（引擎构造时仍会拦）').toEqual({ shutterS: 0.0167, samples: 600 });
    expect(parse('0.0167:600', 0), '非正数的上限视同不传').toEqual({ shutterS: 0.0167, samples: 600 });
  });

  it('文本契约：参数只在显式传入时进 SensorCam 选项；解析在 demo() 内（失败 → __DEMO_OK=false）；面板显示当前参数', () => {
    expect(PAGE).toContain("const MOTION_BLUR_RAW = urlQ.get('motionBlur');");
    expect(PAGE).toMatch(/const motionBlur = MOTION_BLUR_RAW === null \? null : parseMotionBlurParam\(MOTION_BLUR_RAW, engineApi\.MOTION_BLUR_MAX_SAMPLES\);/);
    // 解析发生在 demo() 的 try 之内（IIFE 的 catch 会置 __DEMO_OK=false 并显示错误面板）
    const demoStart = PAGE.indexOf('async function demo(viewer, engineApi) {');
    const parseAt = PAGE.indexOf('parseMotionBlurParam(MOTION_BLUR_RAW, engineApi.MOTION_BLUR_MAX_SAMPLES)');
    const iifeTry = PAGE.indexOf('try {\n        await demo(viewer, engine);');
    expect(demoStart).toBeGreaterThan(-1);
    expect(parseAt).toBeGreaterThan(demoStart);
    expect(iifeTry).toBeGreaterThan(parseAt);
    expect(PAGE.indexOf('window.__DEMO_OK = false;', iifeTry)).toBeGreaterThan(iifeTry);
    expect(PAGE).toContain('...(motionBlur ? { motionBlur } : {}),');     // 缺省不传该键
    expect(PAGE).toContain('window.__MOTION_BLUR = motionBlur;');
    // 面板的「运动模糊」行统一由 motionBlurStatusLines 生成（行为见下一条用例）
    expect(PAGE).toContain("motionBlurStatusLines(motionBlur, POSE_SSE) + '\\n' +");
  });

  it('行为：motionBlurStatusLines（抽出页面源码执行）——关闭 / 开启 / pose=sse 下提示「无模糊效果，只有 K 倍渲染开销」', () => {
    // eslint-disable-next-line @typescript-eslint/no-implied-eval -- 被测对象就是页面里的这段源码
    const lines = new Function(`${extractFunction(PAGE, 'motionBlurStatusLines')}; return motionBlurStatusLines;`)() as
      (mb: { shutterS: number; samples: number } | null, poseSse: boolean) => string;
    expect(lines(null, false)).toBe('运动模糊: 关');
    expect(lines(null, true)).toBe('运动模糊: 关');                     // 没开就没有提示
    const on = lines({ shutterS: 0.0167, samples: 6 }, false);
    expect(on).toContain('运动模糊: 快门 16.700ms × 6 子样本');
    expect(on).not.toContain('pose=sse');
    // pose=sse：位姿源取最新帧、不随采集时刻变化 → 各子样本同位姿，没有模糊效果
    const sse = lines({ shutterS: 0.0167, samples: 6 }, true);
    expect(sse).toContain('运动模糊: 快门 16.700ms × 6 子样本');
    expect(sse).toContain('pose=sse 位姿源不随采集时刻变化，运动模糊无效果，只有 K 倍渲染开销');
  });
});
