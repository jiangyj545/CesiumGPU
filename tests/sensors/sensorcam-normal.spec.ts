/**
 * sensorcam-normal.spec.ts —— F74 表面法向导出纯函数与组装回归（无 GPU）。
 *
 * 覆盖：
 *  1. f16ToF32：IEEE 754 binary16 位型解码全分支（正/负/零/子正规/Inf/NaN）；
 *  2. decodeNormalReadback：256B 行 stride 剥离 + xyz 提取 + a 通道丢弃；
 *  3. buildFrameRecord 缺省路径逐位兼容（normal 缺省不出现）。
 *
 * GPU 路径（copyTextureToBuffer → mapAsync）由 90 页实跑验收覆盖（任务 e），
 * 单测锚定纯函数（与 sensorcam.spec.ts 同惯例：node 无 WebGPU）。
 */
import { describe, expect, it } from 'vitest';
import {
  buildFrameRecord,
  decodeNormalReadback,
  f16ToF32,
} from '../../src/sensors/SensorCam';
import type { FrameRecordInput, SensorFrame } from '../../src/sensors/SensorCam';

// ── f16ToF32：IEEE 754 binary16 位型解码 ─────────────────────────────────────

describe('f16ToF32（binary16 位型 → number，全分支）', () => {
  /** 组装 f16 位型（sign 1 / exp 5 / mantissa 10）。 */
  const f16 = (sign: number, exp: number, man: number): number =>
    (sign << 15) | (exp << 10) | man;

  it('零：+0/-0（exp=0, man=0）', () => {
    expect(f16ToF32(f16(0, 0, 0))).toBe(0);
    expect(Object.is(f16ToF32(f16(1, 0, 0)), -0)).toBe(true);
  });

  it('子正规端点：最小 2^-24，最大 (1023)·2^-24', () => {
    expect(f16ToF32(f16(0, 0, 1))).toBe(2 ** -24);
    expect(f16ToF32(f16(0, 0, 1023))).toBe(1023 * 2 ** -24);
  });

  it('1.0 / -1.0（exp=15, man=0）', () => {
    expect(f16ToF32(f16(0, 15, 0))).toBe(1);
    expect(f16ToF32(f16(1, 15, 0))).toBe(-1);
  });

  it('0.5 与 2.0（指数变化）', () => {
    expect(f16ToF32(f16(0, 14, 0))).toBe(0.5);
    expect(f16ToF32(f16(0, 16, 0))).toBe(2.0);
  });

  it('指数端点：最大正规 65504（exp=30, man=1023），最小正规 2^-14（exp=1, man=0）', () => {
    expect(f16ToF32(f16(0, 30, 1023))).toBe(65504);
    expect(f16ToF32(f16(0, 1, 0))).toBe(2 ** -14);
  });

  it('Inf/NaN（exp=31）', () => {
    expect(f16ToF32(f16(0, 31, 0))).toBe(Infinity);
    expect(f16ToF32(f16(1, 31, 0))).toBe(-Infinity);
    expect(Number.isNaN(f16ToF32(f16(0, 31, 1)))).toBe(true);
  });
});

// ── decodeNormalReadback：stride 剥离 + xyz 提取 ─────────────────────────────

/** 组装 256B 行 stride 的 rgba16float 读回缓冲（每像素 4×f16 位型直填）。 */
function makeReadback(): Uint8Array {
  const W = 3, H = 2, stride = 256;
  const raw = new Uint8Array(stride * H);
  const u16 = new Uint16Array(raw.buffer);
  const put = (x: number, y: number, c: number, bits: number): void => {
    u16[(y * (stride / 2)) + x * 4 + c] = bits;
  };
  // (0,0)=+X、(1,0)=-Y、(2,0)=零向量(天空)；(0,1)=0.5 组合
  const X1 = 15 << 10;                        // 1.0
  const N1 = (1 << 15) | (15 << 10);          // -1.0
  const H5 = 14 << 10;                        // 0.5
  put(0, 0, 0, X1); put(0, 0, 1, 0); put(0, 0, 2, 0); put(0, 0, 3, X1);
  put(1, 0, 0, 0);  put(1, 0, 1, N1); put(1, 0, 2, 0); put(1, 0, 3, X1);
  put(2, 0, 0, 0);  put(2, 0, 1, 0);  put(2, 0, 2, 0); put(2, 0, 3, X1);
  put(0, 1, 0, H5); put(0, 1, 1, 0);  put(0, 1, 2, X1); put(0, 0, 3, X1);
  return raw;
}

describe('decodeNormalReadback（rgba16float 读回字节 → xyz f32）', () => {
  it('3×2 读回缓冲：xyz 提取 + stride 剥离 + a 通道丢弃', () => {
    const raw = makeReadback();
    const out = decodeNormalReadback(raw, 3, 2, 256);
    expect(out.length).toBe(3 * 2 * 3);
    expect(out[0]).toBe(1);      // (0,0) x
    expect(out[1]).toBe(0);      // (0,0) y
    expect(out[2]).toBe(0);      // (0,0) z
    expect(out[3]).toBe(0);      // (1,0) x
    expect(out[4]).toBe(-1);     // (1,0) -Y
    expect(out[5]).toBe(0);      // (1,0) z
    expect(out[6]).toBe(0);      // (2,0) x
    expect(out[7]).toBe(0);      // (2,0) y
    expect(out[8]).toBe(0);      // (2,0) z
    expect(out[9]).toBe(0.5);    // (0,1) x
    expect(out[10]).toBe(0);     // (0,1) y
    expect(out[11]).toBe(1);     // (0,1) z
  });
});

// ── buildFrameRecord vision.normal 组装（F74，对齐 dataset-tools schema）─────

describe('buildFrameRecord vision.normal 组装', () => {
  /** mock 帧 + normal 通道（最小合法 2×1）。 */
  const frameWithNormal = (): SensorFrame => {
    const f = {
      width: 2,
      height: 1,
      rgb: 'data:image/png;base64,MOCK',
      depth: new Float32Array([120, 130]),
      seg: new Uint8Array(8),
      segIds: new Uint32Array(2),
      normal: new Float32Array([1, 0, 0, 0, 0, 0]),
      meta: {
        intrinsics: { fx: 1.2, fy: 1.2, cx: 1, cy: 0.5 },
        hfovDeg: 90,
        tCaptureSim: 3.5,
        camPosEcefM: [-2165334.1, 4733056.5, 3575300.2],
        camQuat: [1, 0, 0, 0],
        nearM: 63.78,
        farM: 145421.52,
        requestedNearM: 1,
        requestedFarM: 500,
        fovYDeg: 45,
        width: 2,
        height: 1,
      },
    } as SensorFrame;
    return f;
  };

  const baseInput = (f: SensorFrame, normalUri?: string): FrameRecordInput => ({
    frame: f,
    scenarioId: 'guanggu',
    episodeId: 'ep001',
    stepIndex: 0,
    simTimeS: 3.5,
    seed: 42n,
    rgbUri: 'data:image/png;base64,MOCK',
    depthUri: 'inline:f32-base64;AAAA',
    segUri: 'inline:rgba-base64',
    commandTargetEnu: [500, 0, -120],
    commandSetpoint: { vx: 8, vy: 0, vz: 0, yawRate: 0 },
    velEnu: [8, 0, 0],
    posEnu: [100, 50, 120],
    normalUri,
  });

  it('normalUri + frame.normal 齐备 → vision.normal 全字段（schema 逐字对齐）', () => {
    const rec = buildFrameRecord(baseInput(frameWithNormal(), 'inline:f32xyz-base64;AAAA'));
    const n = rec.vision.normal!;
    expect(Object.keys(n).sort()).toEqual([
      'encoding', 'frame', 'height', 'invalid_marker', 'layout', 'unit', 'uri', 'width',
    ]);
    expect(n.encoding).toBe('f32-xyz');
    expect(n.layout).toBe('interleaved-xyz');
    expect(n.width).toBe(2);
    expect(n.height).toBe(1);
    expect(n.frame).toBe('ecef');
    expect(n.unit).toBe('unit-vector');
    expect(n.invalid_marker).toBe('zero-vector');
    expect(n.uri).toBe('inline:f32xyz-base64;AAAA');
  });

  it('缺省（无 normalUri/frame.normal）→ vision 无 normal 键（旧录制逐位兼容）', () => {
    const recNoFrame = buildFrameRecord(baseInput(frameWithNormal()));        // 有 normal 无 uri
    const recNoUri = buildFrameRecord(baseInput({ ...frameWithNormal(), normal: undefined }, 'inline:f32xyz-base64;AAAA'));
    expect('normal' in recNoFrame.vision).toBe(false);
    expect('normal' in recNoUri.vision).toBe(false);
  });
});
