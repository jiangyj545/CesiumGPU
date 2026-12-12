/**
 * sensorcam-async-readback.spec.ts —— P1-11 SensorCam 异步回读 + Worker 编码 + 有界流水线单测。
 *
 * 覆盖：
 *  1. pngEncoder.ts：对 pngjs 独立解码逐字节往返（filter 0/1/2/3/4、奇宽、256B stride 剥离、
 *     BGRA 转换、1584×805 大图）、CRC32、高性能 bytesToBase64 与 Buffer.toString('base64') 对齐；
 *  2. readbackCodec.ts / sensorEncodeCore.ts：深度线性化与旧实现逐元素一致（<1e-6）、
 *     法向 65536 全值 f16 LUT 与 f16ToF32 逐位一致、全通道 processEncodeJob 往返、WorkerPool 降级；
 *  3. SensorRecorder 有界流水线（fake timer）：在飞上限 maxInFlight（缺省 2 / 可配 1,3）、
 *     乱序完成严格保序 + queueDepth、droppedMs 仅在队满时计、单帧失败不卡队头、位姿快照时机、
 *     onFrame 回调异常不泄漏在飞槽位且不阻断排空、status() 字段增补兼容性。
 */
import { describe, expect, it, vi } from 'vitest';
import { PNG } from 'pngjs';
import {
  bytesToBase64,
  crc32,
  encodePngDataUrl,
  encodePngRgba,
} from '../../src/sensors/pngEncoder';
import type { PngFilterType } from '../../src/sensors/pngEncoder';
import {
  decodeNormalReadback,
  f16ToF32,
  f32ToBase64,
  linearizeDepthBuffer,
  linearizeDepthMeters,
} from '../../src/sensors/readbackCodec';
import { processEncodeJob } from '../../src/sensors/sensorEncodeCore';
import { SensorEncodeWorkerPool } from '../../src/sensors/sensorWorkerPool';
import { SensorRecorder } from '../../src/sensors/SensorCam';
import type {
  FrameRecord,
  PoseMock,
  SensorCam,
  SensorFrame,
  SensorPose,
} from '../../src/sensors/SensorCam';

/** 确定性伪随机 RGBA 生成器（覆含边界 0 / 255、渐变与高频纹理）。 */
function makePatternRgba(w: number, h: number, seed = 1337): Uint8Array {
  const out = new Uint8Array(w * h * 4);
  let s = seed >>> 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      const i = (y * w + x) * 4;
      out[i] = ((x * 7 + y * 3) ^ (s >>> 24)) & 0xff;
      out[i + 1] = ((x * 5 + y * 11) ^ (s >>> 16)) & 0xff;
      out[i + 2] = ((x * 13 + y * 17) ^ (s >>> 8)) & 0xff;
      out[i + 3] = (x + y) % 19 === 0 ? (s & 0xff) : 255;
    }
  }
  return out;
}

/** 构造带 256B 对齐行 stride 的源缓冲（行尾填充 0xA5 哨兵以检验剥离）。 */
function packWith256Stride(tight: Uint8Array, w: number, h: number, elemBytes: number): {
  padded: Uint8Array;
  bytesPerRow: number;
} {
  const rowBytes = w * elemBytes;
  const bytesPerRow = Math.ceil(rowBytes / 256) * 256;
  const padded = new Uint8Array(bytesPerRow * h);
  padded.fill(0xa5);
  for (let y = 0; y < h; y++) {
    padded.set(tight.subarray(y * rowBytes, (y + 1) * rowBytes), y * bytesPerRow);
  }
  return { padded, bytesPerRow };
}

// ── 1. PNG 编码纯模块（pngjs 独立解码逐字节往返）──────────────────────────────

describe('pngEncoder（零依赖 Worker PNG 编码器 → pngjs 独立解码逐字节往返）', () => {
  it('CRC32 标准测试向量 "123456789" === 0xcbf43926', () => {
    const data = new TextEncoder().encode('123456789');
    expect(crc32(data)).toBe(0xcbf43926);
  });

  it('bytesToBase64 对各余数与大缓冲与 Node Buffer base64 逐字符相等', () => {
    for (const len of [0, 1, 2, 3, 4, 5, 63, 64, 65, 32768, 100003]) {
      const buf = new Uint8Array(len);
      for (let i = 0; i < len; i++) buf[i] = (i * 131 + 17) & 0xff;
      expect(bytesToBase64(buf)).toBe(Buffer.from(buf).toString('base64'));
    }
  });

  it('模块顶层不依赖 TextDecoder（懒初始化：加载零副作用，首次非空编码才创建并复用）', async () => {
    const OrigTextDecoder = globalThis.TextDecoder;
    vi.resetModules();
    vi.stubGlobal('TextDecoder', undefined);
    try {
      const mod = await import('../../src/sensors/pngEncoder');
      expect(mod.bytesToBase64(new Uint8Array(0))).toBe('');

      let ctorCalls = 0;
      class SpyTextDecoder extends OrigTextDecoder {
        constructor(label?: string, options?: TextDecoderOptions) {
          super(label, options);
          ctorCalls += 1;
        }
      }
      vi.stubGlobal('TextDecoder', SpyTextDecoder);
      expect(mod.bytesToBase64(new Uint8Array([72, 105]))).toBe('SGk=');
      expect(mod.bytesToBase64(new Uint8Array([1, 2, 3]))).toBe('AQID');
      expect(ctorCalls).toBe(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it.each<PngFilterType>([0, 1, 2, 3, 4])(
    'filter=%i 编码经 pngjs 解码逐字节相等（含奇宽 13×11）',
    async (filter) => {
      const w = 13, h = 11;
      const rgba = makePatternRgba(w, h, 42 + filter);
      const png = await encodePngRgba(rgba, w, h, { filter });
      const dec = PNG.sync.read(Buffer.from(png));
      expect(dec.width).toBe(w);
      expect(dec.height).toBe(h);
      expect(Buffer.compare(dec.data, Buffer.from(rgba))).toBe(0);
    },
  );

  it('奇宽与极小尺寸（1×1、3×5、7×3、63×17）全部逐字节往返', async () => {
    for (const [w, h] of [[1, 1], [3, 5], [7, 3], [63, 17]] as const) {
      const rgba = makePatternRgba(w, h, w * 100 + h);
      const png = await encodePngRgba(rgba, w, h, { filter: 4 });
      const dec = PNG.sync.read(Buffer.from(png));
      expect(dec.width).toBe(w);
      expect(dec.height).toBe(h);
      expect(Buffer.compare(dec.data, Buffer.from(rgba))).toBe(0);
    }
  });

  it('256B 行 stride 剥离（奇宽 17×9，行尾哨兵 0xA5 不泄漏）', async () => {
    const w = 17, h = 9;
    const tight = makePatternRgba(w, h, 999);
    const { padded, bytesPerRow } = packWith256Stride(tight, w, h, 4);
    expect(bytesPerRow).toBe(256);

    for (const filter of [0, 1, 2, 3, 4] as const) {
      const png = await encodePngRgba(padded, w, h, { filter, bytesPerRow });
      const dec = PNG.sync.read(Buffer.from(png));
      expect(dec.width).toBe(w);
      expect(dec.height).toBe(h);
      expect(Buffer.compare(dec.data, Buffer.from(tight))).toBe(0);
    }
  });

  it('BGRA→RGBA 通道交换编码经 pngjs 解码还原为正确 RGBA', async () => {
    const w = 15, h = 7;
    const rgba = makePatternRgba(w, h, 2026);
    const bgra = new Uint8Array(rgba.length);
    for (let i = 0; i < rgba.length; i += 4) {
      bgra[i] = rgba[i + 2]!;
      bgra[i + 1] = rgba[i + 1]!;
      bgra[i + 2] = rgba[i]!;
      bgra[i + 3] = rgba[i + 3]!;
    }
    const { padded, bytesPerRow } = packWith256Stride(bgra, w, h, 4);
    for (const filter of [0, 1, 4] as const) {
      const png = await encodePngRgba(padded, w, h, { filter, bytesPerRow, pixelFormat: 'bgra' });
      const dec = PNG.sync.read(Buffer.from(png));
      expect(Buffer.compare(dec.data, Buffer.from(rgba))).toBe(0);
    }
  });

  it('1584×805 大图（完整采集分辨率）dataURL 经 pngjs 解码逐字节往返', async () => {
    const w = 1584, h = 805;
    const rgba = makePatternRgba(w, h, 777);
    const dataUrl = await encodePngDataUrl(rgba, w, h, { filter: 1 });
    expect(dataUrl.startsWith('data:image/png;base64,')).toBe(true);
    const pngBuf = Buffer.from(dataUrl.slice('data:image/png;base64,'.length), 'base64');
    const dec = PNG.sync.read(pngBuf);
    expect(dec.width).toBe(w);
    expect(dec.height).toBe(h);
    expect(Buffer.compare(dec.data, Buffer.from(rgba))).toBe(0);
  }, 15000);
});

// ── 2. 深度/法向 Worker 解码与编码核心（与旧实现逐元素一致）──────────────────

describe('readbackCodec & sensorEncodeCore（与主线程旧实现逐元素一致）', () => {
  it('linearizeDepthBuffer（256B stride + 对齐/非对齐）与旧 linearizeDepthMeters 误差 <1e-6', () => {
    const w = 19, h = 7;
    const nearNorm = 1e-5;
    const farNorm = 0.0228;
    const rawF32 = new Float32Array(w * h);
    for (let i = 0; i < rawF32.length; i++) {
      rawF32[i] = i / Math.max(1, rawF32.length - 1);
    }
    const { padded, bytesPerRow } = packWith256Stride(
      new Uint8Array(rawF32.buffer), w, h, 4,
    );

    // 4 字节对齐路径
    const fast = linearizeDepthBuffer(padded, w, h, bytesPerRow, nearNorm, farNorm);
    // 非 4 字节对齐路径（byteOffset = 1）
    const shiftedBuf = new Uint8Array(padded.length + 1);
    shiftedBuf.set(padded, 1);
    const unaligned = linearizeDepthBuffer(
      shiftedBuf.subarray(1), w, h, bytesPerRow, nearNorm, farNorm,
    );

    for (let i = 0; i < rawF32.length; i++) {
      const ref = Math.fround(linearizeDepthMeters(rawF32[i]!, nearNorm, farNorm));
      expect(Math.abs(fast[i]! - ref)).toBeLessThan(1e-6);
      expect(fast[i]).toBe(unaligned[i]);
    }
  });

  it('decodeNormalReadback 的 65536 项 f16 LUT 与 f16ToF32 覆盖全部 uint16 位型逐位一致', () => {
    // 16384 像素 × 4×u16 = 65536 个位型，前 3 通道即可覆盖全集（多拆几行，带 256B stride）
    const total = 65536;
    const pixels = Math.ceil(total / 3);
    const w = 64;
    const h = Math.ceil(pixels / w);
    const bytesPerRow = Math.ceil((w * 8) / 256) * 256;
    const raw = new Uint8Array(bytesPerRow * h);
    const u16 = new Uint16Array(raw.buffer);
    let bitVal = 0;
    for (let y = 0; y < h; y++) {
      const rowBase = y * (bytesPerRow >> 1);
      for (let x = 0; x < w; x++) {
        const p = rowBase + x * 4;
        u16[p] = bitVal < 65536 ? bitVal++ : 0;
        u16[p + 1] = bitVal < 65536 ? bitVal++ : 0;
        u16[p + 2] = bitVal < 65536 ? bitVal++ : 0;
        u16[p + 3] = 0x3c00; // a=1.0（应丢弃）
      }
    }

    const decoded = decodeNormalReadback(raw, w, h, bytesPerRow);
    for (let b = 0; b < 65536; b++) {
      const expected = Math.fround(f16ToF32(b));
      const actual = decoded[b]!;
      if (Number.isNaN(expected)) {
        expect(Number.isNaN(actual)).toBe(true);
      } else {
        expect(Object.is(actual, expected)).toBe(true);
      }
    }
  });

  it('processEncodeJob + WorkerPool 降级：RGB + depth + normal + stereo 全通道往返一致', async () => {
    const w = 11, h = 5;
    const rgba = makePatternRgba(w, h, 314);
    const rightRgba = makePatternRgba(w, h, 271);

    const depthRaw = new Float32Array(w * h);
    for (let i = 0; i < depthRaw.length; i++) depthRaw[i] = 0.05 + (i / depthRaw.length) * 0.9;
    const depthPack = packWith256Stride(new Uint8Array(depthRaw.buffer), w, h, 4);

    const normalRaw = new Uint16Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      normalRaw[i * 4] = 0x3c00;     // 1.0
      normalRaw[i * 4 + 1] = 0x0000; // 0.0
      normalRaw[i * 4 + 2] = 0xbc00; // -1.0
      normalRaw[i * 4 + 3] = 0x4000; // 2.0 (dropped)
    }
    const normalPack = packWith256Stride(new Uint8Array(normalRaw.buffer), w, h, 8);

    const pool = new SensorEncodeWorkerPool(2);
    const res = await pool.encode({
      width: w,
      height: h,
      rgb: { buffer: rgba.slice().buffer, bytesPerRow: w * 4, filter: 1 },
      depth: {
        buffer: depthPack.padded.slice().buffer,
        bytesPerRow: depthPack.bytesPerRow,
        nearNorm: 1e-5,
        farNorm: 0.0228,
        wantUri: true,
      },
      normal: {
        buffer: normalPack.padded.slice().buffer,
        bytesPerRow: normalPack.bytesPerRow,
        wantUri: true,
      },
      rightRgb: { buffer: rightRgba.slice().buffer, bytesPerRow: w * 4, filter: 0 },
      rightDepth: {
        buffer: depthPack.padded.slice().buffer,
        bytesPerRow: depthPack.bytesPerRow,
        nearNorm: 1e-5,
        farNorm: 0.0228,
        wantUri: true,
      },
    });
    pool.dispose();

    // RGB PNG 逐字节校验
    const decLeft = PNG.sync.read(Buffer.from(res.rgbDataUrl!.split(',')[1]!, 'base64'));
    expect(Buffer.compare(decLeft.data, Buffer.from(rgba))).toBe(0);
    const decRight = PNG.sync.read(Buffer.from(res.rightRgbDataUrl!.split(',')[1]!, 'base64'));
    expect(Buffer.compare(decRight.data, Buffer.from(rightRgba))).toBe(0);

    // depth 数组 + base64 URI 校验
    expect(res.depth!.length).toBe(w * h);
    expect(res.depthUri).toBe(`inline:f32-base64;${f32ToBase64(res.depth!)}`);
    expect(res.rightDepthUri).toBe(res.depthUri);

    // normal 数组 + base64 URI 校验
    expect(res.normal!.length).toBe(w * h * 3);
    expect(res.normal![0]).toBe(1);
    expect(res.normal![1]).toBe(0);
    expect(res.normal![2]).toBe(-1);
    expect(res.normalUri).toBe(`inline:f32xyz-base64;${f32ToBase64(res.normal!)}`);

    // 直接调 processEncodeJob 也返回完整 transfers 列表
    const direct = await processEncodeJob({
      width: w,
      height: h,
      depth: {
        buffer: depthPack.padded.slice().buffer,
        bytesPerRow: depthPack.bytesPerRow,
        nearNorm: 1e-5,
        farNorm: 0.0228,
        wantUri: false,
      },
    });
    expect(direct.transfers).toHaveLength(1);
    expect(direct.result.depthUri).toBeUndefined();
  });
});

// ── 3. 有界多帧流水线（SensorRecorder fake-timer 单测）──────────────────────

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

function makeFrameWithTag(tag: number, tSim: number): SensorFrame {
  return {
    width: 2,
    height: 2,
    rgb: `data:image/png;base64,FRAME_${tag}`,
    depth: new Float32Array([100 + tag, 101 + tag, 102 + tag, 103 + tag]),
    seg: new Uint8Array(16),
    segIds: new Uint32Array(4),
    encodedUris: { depthUri: `inline:f32-base64;PRE_${tag}` },
    meta: {
      intrinsics: { fx: 2, fy: 2, cx: 1, cy: 1 },
      hfovDeg: 90,
      tCaptureSim: tSim,
      camPosEcefM: [tag, 0, 0],
      camQuat: [1, 0, 0, 0],
      nearM: 1,
      farM: 1000,
      requestedNearM: 1,
      requestedFarM: 1000,
      fovYDeg: 45,
      width: 2,
      height: 2,
    },
    timing: { render: 0.5, rgbEncode: 10 },
  };
}

const makePoseMock = (lonOffset = 0): PoseMock => ({
  pose: {
    lonDeg: 114.393 + lonOffset,
    latDeg: 30.5,
    heightM: 120,
    headingRad: 0,
    pitchRad: -Math.PI / 2,
    rollRad: 0,
  },
  targetEnu: [500, 0, -120],
  setpoint: { vx: 8, vy: 0, vz: 0, yawRate: 0 },
  velEnu: [8, 0, 0],
  posEnu: [lonOffset * 100, 0, 120],
});

const tickOf = (rec: SensorRecorder) =>
  (rec as unknown as { _tick(): Promise<void> })._tick.bind(rec)();

describe('SensorRecorder 有界多帧流水线（fake timer）', () => {
  it('缺省 maxInFlight=2：允许 2 帧并发在飞，第 3 次 tick 队满丢弃并仅在队满计 droppedMs', async () => {
    const resolvers: Array<() => void> = [];
    const cam = {
      capture: (_pose: SensorPose, t: number) =>
        new Promise<SensorFrame>((resolve) => {
          const idx = resolvers.length;
          resolvers.push(() => resolve(makeFrameWithTag(idx, t)));
        }),
    } as unknown as SensorCam;

    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 20, // period = 50ms
      scenarioId: 's',
      episodeId: 'e',
      poseAt: () => makePoseMock(),
      timers,
    });
    expect(rec.maxInFlight).toBe(2);
    rec.start();

    const p0 = tickOf(rec);
    const p1 = tickOf(rec);
    expect(rec.status().inFlight).toBe(2);
    expect(rec.status().droppedMs).toBe(0);

    // 队满：第 3、4 次 tick 被跳过，各自累加 50ms droppedMs
    await tickOf(rec);
    await tickOf(rec);
    expect(resolvers).toHaveLength(2);
    expect(rec.status().droppedMs).toBeCloseTo(100, 6);

    // 释放两帧后，新 tick 可正常进入，且前两帧不额外计 droppedMs
    resolvers[0]!();
    resolvers[1]!();
    await Promise.all([p0, p1]);
    expect(rec.status().inFlight).toBe(0);
    expect(rec.status().nFrames).toBe(2);
    expect(rec.status().droppedMs).toBeCloseTo(100, 6);

    // 复用预编码 depthUri
    const res = await rec.stop();
    expect(res.frames[0]!.vision.depth.uri).toBe('inline:f32-base64;PRE_0');
    expect(res.frames[1]!.vision.depth.uri).toBe('inline:f32-base64;PRE_1');
    expect(rec.status().timing.frames).toBe(2);
  });

  it('乱序完成严格按 seq 保序入队与触发 onFrame，queueDepth 准确反映待排空数', async () => {
    const resolvers: Array<() => void> = [];
    const cam = {
      capture: (_pose: SensorPose, t: number) =>
        new Promise<SensorFrame>((resolve) => {
          const idx = resolvers.length;
          resolvers.push(() => resolve(makeFrameWithTag(idx, t)));
        }),
    } as unknown as SensorCam;

    const { timers } = makeFakeTimers();
    const onFrameOrder: number[] = [];
    const rec = new SensorRecorder(cam, {
      hz: 10,
      maxInFlight: 3,
      scenarioId: 's',
      episodeId: 'e',
      poseAt: () => makePoseMock(),
      timers,
      onFrame: (record: FrameRecord) => { onFrameOrder.push(record.step_index); },
    });
    rec.start();

    const p0 = tickOf(rec);
    const p1 = tickOf(rec);
    const p2 = tickOf(rec);
    expect(rec.status().inFlight).toBe(3);

    // 故意按 2 → 1 → 0 逆序完成！
    resolvers[2]!();
    await p2;
    expect(rec.status().nFrames).toBe(0);
    expect(rec.status().queueDepth).toBe(1);

    resolvers[1]!();
    await p1;
    expect(rec.status().nFrames).toBe(0);
    expect(rec.status().queueDepth).toBe(2);

    resolvers[0]!();
    await p0;
    expect(rec.status().nFrames).toBe(3);
    expect(rec.status().queueDepth).toBe(0);
    expect(onFrameOrder).toEqual([0, 1, 2]);

    const res = await rec.stop();
    expect(res.frames.map((f) => f.step_index)).toEqual([0, 1, 2]);
    expect(res.frames.map((f) => f.vision.rgb.uri)).toEqual([
      'data:image/png;base64,FRAME_0',
      'data:image/png;base64,FRAME_1',
      'data:image/png;base64,FRAME_2',
    ]);
  });

  it('首帧失败（reject）不阻塞后续序号提交，stop 正常排空', async () => {
    const controls: Array<{ ok: () => void; fail: () => void }> = [];
    const cam = {
      capture: (_pose: SensorPose, t: number) =>
        new Promise<SensorFrame>((resolve, reject) => {
          const idx = controls.length;
          controls.push({
            ok: () => resolve(makeFrameWithTag(idx, t)),
            fail: () => reject(new Error(`boom-${idx}`)),
          });
        }),
    } as unknown as SensorCam;

    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 10, maxInFlight: 2, scenarioId: 's', episodeId: 'e', poseAt: () => makePoseMock(), timers,
    });
    rec.start();
    const p0 = tickOf(rec);
    const p1 = tickOf(rec);

    // 帧 1 先成功，帧 0 后失败
    controls[1]!.ok();
    await p1;
    expect(rec.status().queueDepth).toBe(1);

    controls[0]!.fail();
    await p0;
    const res = await rec.stop();
    expect(res.stats.nFrames).toBe(1);
    expect(res.frames[0]!.step_index).toBe(1);
    expect(rec.status().queueDepth).toBe(0);
  });

  it('位姿与 tSim 快照在 render 那一刻同步取（任何 await 之前），两帧互不串位姿', async () => {
    const events: string[] = [];
    let currentPoseIdx = 0;
    const encodeResolvers: Array<() => void> = [];

    // 模拟真实 SensorCam.captureDeferred：先同步执行 snapPose + render，再异步编码
    const cam = {
      captureDeferred: (snapPose: () => { pose: SensorPose; tCaptureSim: number }) => {
        events.push('before-snap');
        const snapped = snapPose();
        const tag = Math.round((snapped.pose.lonDeg - 114.393) * 10);
        events.push(`render-${tag}`);
        return new Promise<SensorFrame>((resolve) => {
          encodeResolvers.push(() => {
            events.push(`encode-done-${tag}`);
            resolve(makeFrameWithTag(tag, snapped.tCaptureSim));
          });
        });
      },
    } as unknown as SensorCam;

    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 10,
      maxInFlight: 2,
      scenarioId: 's',
      episodeId: 'e',
      poseAt: () => {
        const idx = currentPoseIdx++;
        events.push(`poseAt-${idx}`);
        return makePoseMock(idx * 0.1);
      },
      timers,
    });
    rec.start();

    // 触发第 0 帧：poseAt-0 与 render-0 必须在返回 Promise 前同步执行完毕
    const p0 = tickOf(rec);
    expect(events).toEqual(['before-snap', 'poseAt-0', 'render-0']);

    // 第 0 帧仍在编码时触发第 1 帧：poseAt-1 与 render-1 紧接着同步完成
    const p1 = tickOf(rec);
    expect(events).toEqual(['before-snap', 'poseAt-0', 'render-0', 'before-snap', 'poseAt-1', 'render-1']);

    // 第 1 帧先编码完、第 0 帧后编码完
    encodeResolvers[1]!();
    encodeResolvers[0]!();
    await Promise.all([p0, p1]);

    const res = await rec.stop();
    expect(res.frames).toHaveLength(2);
    // 各自保留对应 render 时刻快照的 pos_enu 与 frame tag，无串帧
    expect(res.frames[0]!.action.pos_enu[0]).toBeCloseTo(0, 6);
    expect(res.frames[1]!.action.pos_enu[0]).toBeCloseTo(10, 6);
    expect(res.frames[0]!.vision.rgb.uri).toBe('data:image/png;base64,FRAME_0');
    expect(res.frames[1]!.vision.rgb.uri).toBe('data:image/png;base64,FRAME_1');
  });

  it('onFrame 回调抛异常不泄漏在飞槽位：下一 tick 仍正常出帧、inFlight 归零（回归旧实现每帧自恢复语义）', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const cam = {
      capture: async (_pose: SensorPose, t: number) => makeFrameWithTag(0, t),
    } as unknown as SensorCam;
    let onFrameCalls = 0;
    const { timers } = makeFakeTimers();
    // maxInFlight=1：若槽位泄漏（计数停在 1），第 2 次 tick 必被当作队满跳过
    const rec = new SensorRecorder(cam, {
      hz: 10, maxInFlight: 1, scenarioId: 's', episodeId: 'e', poseAt: () => makePoseMock(), timers,
      onFrame: () => {
        onFrameCalls += 1;
        if (onFrameCalls === 1) throw new Error('consumer boom');
      },
    });
    rec.start();
    try {
      await tickOf(rec);   // 第 1 帧：onFrame 抛异常
      expect(rec.status().inFlight).toBe(0);
      expect(rec.status().queueDepth).toBe(0);
      expect(rec.status().nFrames).toBe(1);   // 帧已保留（与旧实现 push 后 catch 语义一致）
      expect(rec.status().droppedMs).toBe(0);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(String(warnSpy.mock.calls[0]![1])).toContain('consumer boom');

      await tickOf(rec);   // 第 2 帧：正常出帧，证明槽位未泄漏
      expect(rec.status().inFlight).toBe(0);
      expect(rec.status().nFrames).toBe(2);
      expect(onFrameCalls).toBe(2);
      expect(warnSpy).toHaveBeenCalledTimes(1);   // 第 2 帧不再告警

      const res = await rec.stop();
      expect(res.stats.nFrames).toBe(2);
      expect(res.frames.map((f) => f.step_index)).toEqual([0, 1]);
      // 异常帧的 timing 仍被记录（onFrame 抛异常不跳过 recordFrame）
      expect(rec.status().timing.frames).toBe(2);
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('onFrame 抛异常不阻断同批其余 ready 帧排空（乱序完成后 0→1 连续提交）', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const resolvers: Array<() => void> = [];
    const cam = {
      capture: (_pose: SensorPose, t: number) =>
        new Promise<SensorFrame>((resolve) => {
          const idx = resolvers.length;
          resolvers.push(() => resolve(makeFrameWithTag(idx, t)));
        }),
    } as unknown as SensorCam;
    const onFrameOrder: number[] = [];
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 10, maxInFlight: 2, scenarioId: 's', episodeId: 'e', poseAt: () => makePoseMock(), timers,
      onFrame: (record: FrameRecord) => {
        onFrameOrder.push(record.step_index);
        if (record.step_index === 0) throw new Error('first-frame consumer boom');
      },
    });
    rec.start();
    try {
      const p0 = tickOf(rec);
      const p1 = tickOf(rec);
      // 帧 1 先完成（队头 0 未到，暂存）；帧 0 后完成且其 onFrame 抛异常
      resolvers[1]!();
      await p1;
      expect(rec.status().queueDepth).toBe(1);
      resolvers[0]!();
      await p0;

      // 同一次 drain 内：帧 0 的异常被捕获后继续提交帧 1，两帧均入集、inFlight 归零
      expect(onFrameOrder).toEqual([0, 1]);
      expect(rec.status().nFrames).toBe(2);
      expect(rec.status().inFlight).toBe(0);
      expect(rec.status().queueDepth).toBe(0);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      const res = await rec.stop();
      expect(res.frames.map((f) => f.step_index)).toEqual([0, 1]);
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('配对契约：poseAt 入参 === snapPose.tCaptureSim === record.sim_time_s，乱序完成下仍按序一一对应（90 页 SSE 真值按 tCaptureSim 配对的依据）', async () => {
    const poseAtArgs: number[] = [];
    const snappedArgs: number[] = [];
    const encodeResolvers: Array<() => void> = [];
    const cam = {
      captureDeferred: (snapPose: () => { pose: SensorPose; tCaptureSim: number }) => {
        const snapped = snapPose();
        snappedArgs.push(snapped.tCaptureSim);
        return new Promise<SensorFrame>((resolve) => {
          encodeResolvers.push(() => resolve(makeFrameWithTag(snappedArgs.length, snapped.tCaptureSim)));
        });
      },
    } as unknown as SensorCam;
    const onFramePairs: Array<[number, number]> = [];
    const { timers } = makeFakeTimers();
    const rec = new SensorRecorder(cam, {
      hz: 10, maxInFlight: 2, scenarioId: 's', episodeId: 'e',
      poseAt: (t) => { poseAtArgs.push(t); return makePoseMock(); },
      timers,
      onFrame: (record: FrameRecord, frame: SensorFrame) => {
        onFramePairs.push([record.sim_time_s, frame.meta.tCaptureSim]);
      },
    });
    rec.start();
    const p0 = tickOf(rec);
    const p1 = tickOf(rec);
    expect(poseAtArgs).toHaveLength(2);
    expect(snappedArgs).toEqual(poseAtArgs);   // 逐帧恒等（同一 number 值，非近似）

    encodeResolvers[1]!();
    encodeResolvers[0]!();
    await Promise.all([p0, p1]);
    await rec.stop();

    // onFrame 按 seq 顺序收到 [sim_time_s, tCaptureSim]，且与 poseAt 入参按序精确相等
    expect(onFramePairs).toEqual([
      [poseAtArgs[0], poseAtArgs[0]],
      [poseAtArgs[1], poseAtArgs[1]],
    ]);
  });
});
