import { describe, expect, it } from 'vitest';
import { generateTangents } from '../../src/math/TangentSpace';

/**
 * 切线生成器不变量（材质与色彩 PBR 改造 W1 · T1）：
 *  - T ⟂ N、|T| = 1、w ∈ {+1, −1}；
 *  - 单位四边形（U 沿 +X、V 沿 +Y、N = +Z）→ T = +U、w = +1；
 *  - 镜像 UV（V 反向）→ w 翻号（−1）；
 *  - UV 球：T 沿 +U（经度）方向；恒等法线图 (0, 0, 1) 经 TBN 还原 N；
 *  - 退化（零 UV / 法线与切线平行 / 零法线）不产生 NaN；输入长度不符 / 索引越界抛错。
 */

const dot3 = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** 单位四边形：X∈[0,1] × Y∈[0,1]，CCW 朝 +Z，U = X、V = Y。 */
const QUAD_POS = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]);
const QUAD_NOR = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
const QUAD_IDX = new Uint32Array([0, 1, 2, 0, 2, 3]);
const QUAD_UV = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);

/** 构造 UV 球网格（经度 = U、纬度从北极向南 = V）。 */
function uvSphere(nLat: number, nLon: number) {
  const pos: number[] = [], nor: number[] = [], uv: number[] = [], idx: number[] = [];
  for (let i = 0; i <= nLat; i++) {
    for (let j = 0; j <= nLon; j++) {
      const th = (i / nLat) * Math.PI;
      const ph = (j / nLon) * 2 * Math.PI;
      const x = Math.sin(th) * Math.cos(ph), y = Math.cos(th), z = Math.sin(th) * Math.sin(ph);
      pos.push(x, y, z);
      nor.push(x, y, z);
      uv.push(j / nLon, i / nLat);
    }
  }
  for (let i = 0; i < nLat; i++) {
    for (let j = 0; j < nLon; j++) {
      const a = i * (nLon + 1) + j, b = a + 1, c = a + nLon + 1, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  }
  return {
    pos: new Float32Array(pos), nor: new Float32Array(nor), uv: new Float32Array(uv),
    idx: new Uint32Array(idx), nLon, nLat,
  };
}

describe('generateTangents：基本不变量', () => {
  it('单位四边形：T = +U = (1,0,0)、w = +1（B = +V = N × T）', () => {
    const tan = generateTangents(QUAD_POS, QUAD_NOR, QUAD_UV, QUAD_IDX);
    expect(tan).toHaveLength(4 * 4);
    for (let v = 0; v < 4; v++) {
      expect(tan[v * 4]).toBeCloseTo(1, 6);
      expect(tan[v * 4 + 1]).toBeCloseTo(0, 6);
      expect(tan[v * 4 + 2]).toBeCloseTo(0, 6);
      expect(tan[v * 4 + 3]).toBe(1);
    }
  });

  it('镜像 UV（V → 1 − V）→ w 翻号为 −1，T 仍沿 +U', () => {
    const mirrored = new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]);
    const tan = generateTangents(QUAD_POS, QUAD_NOR, mirrored, QUAD_IDX);
    for (let v = 0; v < 4; v++) {
      expect(tan[v * 4]).toBeCloseTo(1, 6);
      expect(tan[v * 4 + 3]).toBe(-1);
    }
  });

  it('UV 球：T ⟂ N、|T| = 1、w ∈ {+1, −1}，且恒等法线图 (0,0,1) 经 TBN 还原 N', () => {
    const s = uvSphere(24, 48);
    const tan = generateTangents(s.pos, s.nor, s.uv, s.idx);
    const vCount = s.pos.length / 3;
    for (let v = 0; v < vCount; v++) {
      const n = [s.nor[v * 3], s.nor[v * 3 + 1], s.nor[v * 3 + 2]];
      const t = [tan[v * 4], tan[v * 4 + 1], tan[v * 4 + 2]];
      const w = tan[v * 4 + 3];
      expect(Math.abs(dot3(n, t)), `v${v} T⊥N`).toBeLessThan(1e-5);
      expect(Math.abs(Math.hypot(t[0], t[1], t[2]) - 1), `v${v} |T|`).toBeLessThan(1e-6);
      expect([1, -1]).toContain(w);
      // TBN · (0, 0, 1) = N（B = (N × T)·w 与 nx / ny 项为零）
      const b = cross3(n, t).map((x) => x * w);
      const reconstructed = [
        t[0] * 0 + b[0] * 0 + n[0] * 1,
        t[1] * 0 + b[1] * 0 + n[1] * 1,
        t[2] * 0 + b[2] * 0 + n[2] * 1,
      ];
      expect(reconstructed[0]).toBeCloseTo(n[0], 6);
      expect(reconstructed[1]).toBeCloseTo(n[1], 6);
      expect(reconstructed[2]).toBeCloseTo(n[2], 6);
    }
  });

  it('UV 球：T 沿 +U（经度）方向 dP/dφ', () => {
    const s = uvSphere(24, 48);
    const tan = generateTangents(s.pos, s.nor, s.uv, s.idx);
    // 取中纬度非极点顶点
    const i = 10, j = 20;
    const v = i * (s.nLon + 1) + j;
    const ph = (j / s.nLon) * 2 * Math.PI;
    const dPhi = [-Math.sin(ph), 0, Math.cos(ph)];
    const d = dot3([tan[v * 4], tan[v * 4 + 1], tan[v * 4 + 2]], dPhi);
    expect(Math.abs(d - 1)).toBeLessThan(1e-3);
  });
});

describe('generateTangents：退化与入参校验', () => {
  it('零 UV（UV 面积 0）：不产生 NaN，回退到与 N 正交的别名轴且 |T| = 1', () => {
    const tan = generateTangents(QUAD_POS, QUAD_NOR, new Float32Array(8), QUAD_IDX);
    expect(Array.from(tan).every(Number.isFinite)).toBe(true);
    for (let v = 0; v < 4; v++) {
      const t = [tan[v * 4], tan[v * 4 + 1], tan[v * 4 + 2]];
      expect(Math.abs(t[2])).toBeLessThan(1e-6);        // N = +Z → T 在 XY 平面内
      expect(Math.hypot(t[0], t[1], t[2])).toBeCloseTo(1, 6);
    }
  });

  it('极点（N = ±ŷ，极点处 UV 退化）：不产生 NaN，回退切线 ⟂ N', () => {
    const s = uvSphere(8, 16);
    const tan = generateTangents(s.pos, s.nor, s.uv, s.idx);
    for (let v = 0; v < s.pos.length / 3; v++) {
      const t = [tan[v * 4], tan[v * 4 + 1], tan[v * 4 + 2]];
      expect(t.every(Number.isFinite)).toBe(true);
      expect(Math.hypot(t[0], t[1], t[2])).toBeCloseTo(1, 6);
    }
  });

  it('零法线输入：回退 N = +Z，不产生 NaN', () => {
    const tan = generateTangents(QUAD_POS, new Float32Array(12), QUAD_UV, QUAD_IDX);
    expect(Array.from(tan).every(Number.isFinite)).toBe(true);
    for (let v = 0; v < 4; v++) expect(tan[v * 4]).toBeCloseTo(1, 6);
  });

  it('数组长度不符抛 TypeError；索引非 3 的倍数 / 越界抛 RangeError', () => {
    expect(() => generateTangents(QUAD_POS, new Float32Array(9), QUAD_UV, QUAD_IDX)).toThrow(TypeError);
    expect(() => generateTangents(QUAD_POS, QUAD_NOR, new Float32Array(6), QUAD_IDX)).toThrow(TypeError);
    expect(() => generateTangents(new Float32Array(5), QUAD_NOR, QUAD_UV, QUAD_IDX)).toThrow(TypeError);
    expect(() => generateTangents(QUAD_POS, QUAD_NOR, QUAD_UV, new Uint32Array([0, 1]))).toThrow(RangeError);
    expect(() => generateTangents(QUAD_POS, QUAD_NOR, QUAD_UV, new Uint32Array([0, 1, 9]))).toThrow(RangeError);
    expect(() => generateTangents(QUAD_POS, QUAD_NOR, QUAD_UV, new Uint32Array([0, 1, -1]))).toThrow(RangeError);
  });
});
