// SplatData 布局常量、f16 位转换与重定心的行为锚点（Task 2）。
import { describe, expect, it } from 'vitest';
import {
  SPLAT_CHUNK,
  SPLAT_STATIC_FLOATS,
  SPLAT_SH_WORDS,
  buildSplatData,
  f16BitsToF32,
  f32ToF16Bits,
  packShF16,
  unpackShF16,
} from '../../src/splats/SplatData';

describe('f16 位转换', () => {
  it('已知向量逐位相等', () => {
    expect(f32ToF16Bits(1)).toBe(0x3c00);
    expect(f32ToF16Bits(-2)).toBe(0xc000);
    expect(f32ToF16Bits(65504)).toBe(0x7bff);
    expect(f16BitsToF32(0x3c00)).toBe(1);
    expect(f16BitsToF32(0xc000)).toBe(-2);
  });

  it('往返相对误差 ≤ 2^-10', () => {
    for (const x of [0.001, 0.1, 1, 3.3, 1000]) {
      expect(Math.abs(f16BitsToF32(f32ToF16Bits(x)) - x) / x).toBeLessThanOrEqual(2 ** -10);
    }
  });

  it('特殊值：±0 / 无穷 / NaN / 最小非规格数', () => {
    expect(f32ToF16Bits(0)).toBe(0);
    expect(f32ToF16Bits(-0)).toBe(0x8000);
    expect(f32ToF16Bits(Infinity)).toBe(0x7c00);
    expect(f32ToF16Bits(-Infinity)).toBe(0xfc00);
    expect(f32ToF16Bits(NaN) & 0x7e00).toBe(0x7e00);
    expect(f16BitsToF32(0x7c00)).toBe(Infinity);
    expect(f16BitsToF32(0x0001)).toBeCloseTo(5.9604645e-8, 10);
    expect(f16BitsToF32(0x8001)).toBeCloseTo(-5.9604645e-8, 10);
  });
});

describe('布局常量', () => {
  it('SPLAT_CHUNK 与 SPLAT_STATIC_FLOATS', () => {
    expect(SPLAT_CHUNK).toBe(262144);
    expect(SPLAT_STATIC_FLOATS).toBe(16);
  });
});

describe('球谐 f16 打包', () => {
  it('阶 1：9 个系数 → 8 个 u32，低 16 位在前，空位为 0', () => {
    const sh = new Uint32Array(SPLAT_SH_WORDS[1]);
    packShF16(sh, 0, 1, [1, -2, 3, 4, 5, 6, 7, 8, 9]);
    expect(sh[0]).toBe(0xc0003c00);
    expect(sh[4] >>> 16).toBe(0);
    const out = new Float32Array(9);
    unpackShF16(sh, 0, 1, out);
    expect([...out]).toEqual([1, -2, 3, 4, 5, 6, 7, 8, 9]);
  });

  it('每个高斯的字数 = [0, 8, 12, 24, 36]', () => {
    expect([...SPLAT_SH_WORDS]).toEqual([0, 8, 12, 24, 36]);
  });

  it('阶 2：24 个系数占满 12 个 u32，逐个可逆', () => {
    const coeffs: number[] = [];
    for (let i = 0; i < 24; i++) coeffs.push(((i % 2 === 0 ? 1 : -1) * (i + 1)) * 0.01);
    const sh = new Uint32Array(SPLAT_SH_WORDS[2]);
    packShF16(sh, 0, 2, coeffs);
    const out = new Float32Array(24);
    unpackShF16(sh, 0, 2, out);
    for (let i = 0; i < 24; i++) {
      expect(Math.abs(out[i] - coeffs[i]) / Math.abs(coeffs[i])).toBeLessThanOrEqual(2 ** -10);
    }
  });
});

describe('buildSplatData：重定心与交错布局', () => {
  it('位置减包围盒中心（f64）；16 个字段各就各位；四元数归一', () => {
    const d = buildSplatData(2, {
      positions: [500000.25, 1, -1, 500002.25, 3, -3],
      scales: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
      rotations: [0, 0, 0, 2, 0, 0, 0, 2],
      rgb: [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
      opacity: [0.25, 0.75],
      shDegree: 0, shRest: null,
    }, { coordinateSystem: null, source: { format: 'ply' } });
    expect(d.center).toEqual([500001.25, 2, -2]);
    expect([d.statics[0], d.statics[1]]).toEqual([-1, -1]);
    expect(d.statics[3]).toBe(0.25);
    expect(d.statics[4]).toBeCloseTo(0.1, 6);
    expect([d.statics[8], d.statics[11]]).toEqual([0, 1]);
    expect(d.statics[12]).toBe(0.5);
    expect(d.statics[15]).toBe(0);
    expect(d.boundsRadius).toBeCloseTo(Math.sqrt(3), 5);
    expect(d.sh).toHaveLength(0);
  });

  it('零四元数归一成 (0,0,0,1)，单点包围半径 0', () => {
    const d = buildSplatData(1, {
      positions: [7, 8, 9], scales: [1, 1, 1], rotations: [0, 0, 0, 0],
      rgb: [1, 1, 1], opacity: [1], shDegree: 0, shRest: null,
    }, { coordinateSystem: null, source: { format: 'spz' } });
    expect([...d.statics.slice(8, 12)]).toEqual([0, 0, 0, 1]);
    expect(d.boundsRadius).toBe(0);
    expect(d.source).toEqual({ format: 'spz' });
  });

  it('shDegree 1：sh 按 count×8 字分配，shRest 系数逐个可逆', () => {
    const shRest = [0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9];
    const d = buildSplatData(1, {
      positions: [1, 2, 3], scales: [1, 1, 1], rotations: [0, 0, 0, 1],
      rgb: [1, 1, 1], opacity: [1], shDegree: 1, shRest,
    }, { coordinateSystem: 'ecef', source: { format: 'ply', version: 1 } });
    expect(d.maxShDegree).toBe(1);
    expect(d.coordinateSystem).toBe('ecef');
    expect(d.sh).toHaveLength(SPLAT_SH_WORDS[1]);
    const out = new Float32Array(9);
    unpackShF16(d.sh, 0, 1, out);
    for (let i = 0; i < 9; i++) {
      expect(Math.abs(out[i] - shRest[i]) / Math.abs(shRest[i])).toBeLessThanOrEqual(2 ** -10);
    }
  });

  it('shDegree > 0 而 shRest 缺省（null）→ throw，拒绝自相矛盾输入（R15）', () => {
    expect(() => buildSplatData(1, {
      positions: [1, 2, 3], scales: [1, 1, 1], rotations: [0, 0, 0, 1],
      rgb: [1, 1, 1], opacity: [1], shDegree: 1, shRest: null,
    }, { coordinateSystem: null, source: { format: 'ply' } })).toThrow(/shRest/);
  });
});
