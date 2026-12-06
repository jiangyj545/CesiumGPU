import { describe, expect, it } from 'vitest';
import { EllipsoidGeometry } from '../../src/scene/EllipsoidGeometry';
import { TileKey } from '../../src/imagery/TileKey';

/**
 * tileSeamWatertight.spec.ts – 影像瓦片公共边顶点逐位相同（P2-21 相关的几何保证）。
 *
 * 背景：P2-21「固定位置 1 px 残差」的根因是影像瓦片的**绘制顺序**依赖纹理上传完成的
 * 先后（`Globe._tilePrimitives` 的 Map 插入序），相邻瓦片公共边上亚像素重叠的像素
 * 「谁后画谁赢」；修复是绘制顺序固定为 tile key 升序（见 globeTileDrawOrder.spec.ts
 * 与平台仓 docs/spikes/p2-21-tile-seam-order.md）。
 *
 * 本文件锁的是并行的几何保证：相邻瓦片各自生成几何，边缘行 / 列现在直接取
 * `north / south / west / east` 端点，而不是插值公式 `north + (south − north) · t`
 * 在 t=1 处的结果（双精度下未必恰等于 `south`；下一块瓦片的北边行是精确的 `north`）。
 * 注意：修复前的顶点在 f32 存储后本就逐位相同——**顶点不是该残差的来源**，这里的
 * 改动是把「公共边水密」从数值巧合变成显式保证；重叠的精确成因未定清，修复不依赖它。
 *
 * 覆盖：
 *   a. 南北相邻（y / y+1）：A 的南边行 === B 的北边行，逐位（Object.is）；
 *   b. 东西相邻（x / x+1）：A 的东边列 === B 的西边列，逐位；
 *   c. 角点：四块瓦片共享的角顶点逐位相同；
 *   d. 回归保护：内部行 / 列仍按插值公式（边缘行才取端点）——非边缘行的值不变。
 */

const P = 8;
const OPTS = { radiusScale: 1, mercatorV: true, skirtDepth: 0.005 } as const;

function geom(z: number, x: number, y: number) {
  const r = new TileKey(z, x, y).rectangle();
  return EllipsoidGeometry.createRegion(r.west, r.south, r.east, r.north, P, OPTS);
}
/** 第 stack 行的 9 个顶点位置（按 slice 顺序） */
function row(g: ReturnType<typeof geom>, stack: number): number[][] {
  const out: number[][] = [];
  for (let slice = 0; slice <= P; slice++) {
    const o = (stack * (P + 1) + slice) * 8;
    out.push([g.vertices[o], g.vertices[o + 1], g.vertices[o + 2]]);
  }
  return out;
}
/** 第 slice 列的 9 个顶点位置（按 stack 顺序） */
function col(g: ReturnType<typeof geom>, slice: number): number[][] {
  const out: number[][] = [];
  for (let stack = 0; stack <= P; stack++) {
    const o = (stack * (P + 1) + slice) * 8;
    out.push([g.vertices[o], g.vertices[o + 1], g.vertices[o + 2]]);
  }
  return out;
}
function expectBitwise(a: number[][], b: number[][], msg: string): void {
  expect(a.length, msg).toBe(b.length);
  for (let i = 0; i < a.length; i++) {
    for (let k = 0; k < 3; k++) {
      expect(Object.is(a[i][k], b[i][k]), `${msg}：第 ${i} 个顶点的第 ${k} 分量 ${a[i][k]} vs ${b[i][k]}`).toBe(true);
    }
  }
}

// 真实采集航线所在的 L18 瓦片 + 若干层级 / 位置的样本
const SAMPLES: Array<[number, number, number]> = [
  [18, 214371, 107732], [18, 214370, 107731], [18, 214372, 107733],
  [16, 53592, 26933], [12, 3349, 1683], [10, 837, 420], [5, 26, 13],
];

describe('影像瓦片公共边顶点逐位相同（P2-21）', () => {
  it('a. 南北相邻：A 的南边行 === B 的北边行（逐位）', () => {
    for (const [z, x, y] of SAMPLES) {
      const a = geom(z, x, y);
      const b = geom(z, x, y + 1);
      expectBitwise(row(a, P), row(b, 0), `L${z} ${x}/${y} 的南边 vs ${x}/${y + 1} 的北边`);
    }
  });

  it('b. 东西相邻：A 的东边列 === B 的西边列（逐位）', () => {
    for (const [z, x, y] of SAMPLES) {
      const a = geom(z, x, y);
      const b = geom(z, x + 1, y);
      expectBitwise(col(a, P), col(b, 0), `L${z} ${x}/${y} 的东边 vs ${x + 1}/${y} 的西边`);
    }
  });

  it('c. 角点：四块瓦片共享的角顶点逐位相同', () => {
    for (const [z, x, y] of SAMPLES) {
      const nw = geom(z, x, y);
      const ne = geom(z, x + 1, y);
      const sw = geom(z, x, y + 1);
      const se = geom(z, x + 1, y + 1);
      const corner = (g: ReturnType<typeof geom>, stack: number, slice: number) => {
        const o = (stack * (P + 1) + slice) * 8;
        return [g.vertices[o], g.vertices[o + 1], g.vertices[o + 2]];
      };
      const ref = corner(nw, P, P);
      for (const [name, c] of [['NE', corner(ne, P, 0)], ['SW', corner(sw, 0, P)], ['SE', corner(se, 0, 0)]] as const) {
        for (let k = 0; k < 3; k++) expect(Object.is(ref[k], c[k]), `L${z} ${x}/${y} 角点 ${name} 第 ${k} 分量`).toBe(true);
      }
    }
  });

  it('d. 回归保护：内部行不受影响——顶点数不变，同一列纬度北→南单调递减', () => {
    const g = geom(18, 214371, 107732);
    // 9×9 表面 + 裙边 2×9 + 2×9 = 117 个顶点
    expect(g.vertices.length).toBe(117 * 8);
    const zAt = (stack: number) => g.vertices[(stack * (P + 1) + 3) * 8 + 2];
    for (let stack = 1; stack <= P; stack++) expect(zAt(stack)).toBeLessThan(zAt(stack - 1));
    // 内部行与两侧边缘行都不同（边缘取端点不会把相邻内部行也改成端点）
    expect(Object.is(zAt(1), zAt(0))).toBe(false);
    expect(Object.is(zAt(P - 1), zAt(P))).toBe(false);
  });
});
