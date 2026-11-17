import { describe, expect, it } from 'vitest';
import {
  computeImagerySkipKeys,
  mercatorDrapingRef,
  readyTerrainSkipKeys,
  terrainDrapingSegments,
} from '../../src/scene/Globe';
import { geographicTileBounds } from '../../src/terrain/TerrainProvider';

/**
 * 第十案回归闸门（2026-11-01 按行拆段根治淡绿色降级块）。第九案定案：
 * draping 降级深度服从 ν₂ 网格定律（drop = ν₂(b)+1，神农架 z11 块
 * b=840=2³·105 → 强制 z7，16 倍模糊=整行淡绿带），单瓦片方案数学上无解；
 * 唯一根治 = 沿跨过的 mercator 行界把块拆成南/北 2 段 sub-primitive，
 * 每段用子矩形各自 mercatorDrapingRef——第九案闸门 6 已证 |lat|≤60°
 * 全层级跨行界 ≤1，故拆 2 段即足且每段回到自身层级（零降级）。
 */

/** 与 mercatorDrapingRef / terrainDrapingSegments 相同的 mercator v。 */
function mercV(latDeg: number): number {
  return (1 - Math.log(Math.tan(Math.PI / 4 + (latDeg * Math.PI) / 180 / 2)) / Math.PI) / 2;
}

/** 块在层级 L 是否被单张 mercator 瓦片完整覆盖（与实现同判据）。 */
function fitsAtLevel(
  r: { west: number; east: number; south: number; north: number },
  L: number
): boolean {
  const EPS = 1e-6;
  const n = 2 ** L;
  return (
    Math.floor(((r.west + 180) / 360) * n + EPS) ===
      Math.floor(((r.east + 180) / 360) * n - EPS) &&
    Math.floor(mercV(r.north) * n + EPS) === Math.floor(mercV(r.south) * n - EPS)
  );
}

/** 块在自己层级跨过的 mercator 行界数（与实现同判据）。 */
function crossingsAtOwnLevel(z: number, r: { south: number; north: number }): number {
  const n = 2 ** z;
  return Math.floor(mercV(r.south) * n - 1e-9) - Math.floor(mercV(r.north) * n + 1e-9);
}

describe('terrainDrapingSegments（第十案：按行拆段）', () => {
  it('闸门 10：神农架 b=840 跨行块 → 恰拆 2 段，每段自身层级即覆盖（原 z7 深降级消除）', () => {
    const z = 11;
    const r = geographicTileBounds(11, 3331, 1373); // 第九案探针块：b=840=2³·105
    expect(crossingsAtOwnLevel(z, r), '前置：整块跨 1 界').toBe(1);
    // 整块参考=最近覆盖祖先 z7（第九案闸门 5 同款），拆段后应到 z11
    expect(mercatorDrapingRef(z, r.west, r.east, r.south, r.north).level).toBe(7);

    const segs = terrainDrapingSegments(z, 3331, 1373);
    expect(segs.length).toBe(2);
    const [nseg, sseg] = segs;
    expect(nseg.id).toBe('n');
    expect(sseg.id).toBe('s');
    // 段矩形互补拼回整块（行界 = 两段共享边）
    expect(nseg.south).toBe(sseg.north);
    expect(nseg.south).toBe(nseg.splitLat);
    expect(nseg.north).toBeCloseTo(r.north, 9);
    expect(sseg.south).toBeCloseTo(r.south, 9);
    // 行界纬度 = 跨过的 mercator 行界 v=(rTop+1)/2^z 反解
    const vBoundary = (Math.floor(mercV(r.north) * 2 ** z + 1e-9) + 1) / 2 ** z;
    expect(nseg.south).toBeCloseTo(
      2 * Math.atan(Math.exp(Math.PI * (1 - 2 * vBoundary))) * (180 / Math.PI) - 90,
      9
    );
    // 每段子矩形在自己层级被单张瓦片完整覆盖 → 参考回到 z11 零降级
    for (const seg of segs) {
      const sr = { west: r.west, east: r.east, south: seg.south, north: seg.north };
      expect(fitsAtLevel(sr, z), `段 ${seg.id} 自层级覆盖`).toBe(true);
      expect(mercatorDrapingRef(z, sr.west, sr.east, sr.south, sr.north).level, `段 ${seg.id} 参考层级`).toBe(z);
    }
  });

  it('闸门 11：|lat|≤60° 全 z 采样——跨 1 界块拆 2 段且每段自层级覆盖；未跨界块空表（零变化）', () => {
    for (let z = 3; z <= 14; z++) {
      const rows = 2 ** z;
      for (let i = 0; i < 48; i++) {
        const y = (i * 13 + Math.floor(rows / 3)) % rows;
        const r = geographicTileBounds(z, 5, y);
        if (r.north > 60 || r.south < -60) continue;
        const crossings = crossingsAtOwnLevel(z, r);
        const segs = terrainDrapingSegments(z, 5, y);
        if (crossings === 0) {
          expect(segs.length, `z${z}/y${y} 未跨界应空表`).toBe(0);
        } else {
          expect(crossings, `z${z}/y${y} 闸门 6 前提`).toBe(1);
          expect(segs.length).toBe(2);
          for (const seg of segs) {
            const sr = { west: r.west, east: r.east, south: seg.south, north: seg.north };
            expect(fitsAtLevel(sr, z), `z${z}/y${y} 段${seg.id} 自层级覆盖`).toBe(true);
            const ref = mercatorDrapingRef(z, sr.west, sr.east, sr.south, sr.north);
            expect(ref.level, `z${z}/y${y} 段${seg.id} 参考层级`).toBe(z);
          }
        }
      }
    }
  });

  it('闸门 12：|lat|>60° 跨 ≥2 行界块 → 空表（防御性单块回退，不拆）', () => {
    let found = false;
    for (let y = 0; y < 4096 && !found; y++) {
      const r = geographicTileBounds(12, 5, y);
      if (r.south < 70 || r.north > 85) continue;
      if (crossingsAtOwnLevel(12, r) >= 2) {
        expect(terrainDrapingSegments(12, 5, y).length, `z12/y${y} 跨 ≥2 界应空表`).toBe(0);
        found = true;
      }
    }
    expect(found, '高纬采样应存在跨 ≥2 行界的块').toBe(true);
  });

  it('闸门 13（本任务最易漏点）：段 key #n/#s 必须聚合到基 key 才能进覆盖查询', () => {
    // computeImagerySkipKeys 的覆盖测试按整块 key（z/x/y）做 has()——
    // ^(\d+)/(\d+)/(\d+)$ 正则只作用于影像 key（本就无 #），但地形段 key
    // 若原样进贡献集则永不匹配 → 拆段块影像壳永不被压制（depth 闪烁回潮）。
    const IMG = '8/205/104';
    // 与该影像瓦片相交的 geographic z8 块（同 noVoidWindow 覆盖构造）
    const n = (iz: number) => 2 ** iz;
    const west = (205 / n(8)) * 360 - 180;
    const east = ((205 + 1) / n(8)) * 360 - 180;
    const north = (Math.atan(Math.sinh(Math.PI * (1 - (2 * 104) / n(8)))) * 180) / Math.PI;
    const south = (Math.atan(Math.sinh(Math.PI * (1 - (2 * (104 + 1)) / n(8)))) * 180) / Math.PI;
    const cols = n(8 + 1);
    const rows = n(8);
    const txS = Math.floor(((west + 180) / 360) * cols);
    const txN = Math.ceil(((east + 180) / 360) * cols) - 1;
    const tyS = Math.floor(((south + 90) / 180) * rows);
    const tyN = Math.ceil(((north + 90) / 180) * rows) - 1;
    const baseKeys: string[] = [];
    for (let tx = txS; tx <= txN; tx++) {
      for (let ty = tyS; ty <= tyN; ty++) baseKeys.push(`8/${tx}/${ty}`);
    }

    const tex = (w: number) => ({ width: w }) as unknown as GPUTexture;
    const fallback = tex(1);

    // ① 全段真实纹理：段 key 聚合出的基 key 进贡献集 → 影像被压制
    const entriesAll = new Map<string, { texture: GPUTexture }>();
    for (const b of baseKeys) {
      entriesAll.set(`${b}#n`, { texture: tex(256) });
      entriesAll.set(`${b}#s`, { texture: tex(256) });
    }
    const ready1 = readyTerrainSkipKeys(entriesAll, fallback);
    for (const b of baseKeys) expect(ready1.has(b), `${b} 基 key 进贡献集`).toBe(true);
    expect(ready1.has(`${baseKeys[0]}#n`), '段 key 不应原样出现').toBe(false);
    const skip1 = computeImagerySkipKeys(ready1, [IMG]);
    expect(skip1.has(IMG)).toBe(true);

    // ② 任一段挂 fallback：整块不贡献覆盖（影像壳垫底，逐瓦片就绪语义）
    const entriesHalf = new Map<string, { texture: GPUTexture }>();
    for (const b of baseKeys) {
      entriesHalf.set(`${b}#n`, { texture: tex(256) });
      entriesHalf.set(`${b}#s`, { texture: fallback });
    }
    expect(readyTerrainSkipKeys(entriesHalf, fallback).has(baseKeys[0])).toBe(false);

    // ③ 未知段后缀同样按基 key 聚合，且有一段 fallback → 整块不算
    const entriesMixed = new Map<string, { texture: GPUTexture }>();
    entriesMixed.set(`${baseKeys[0]}#n`, { texture: tex(256) });
    entriesMixed.set(`${baseKeys[0]}#s`, { texture: tex(256) });
    entriesMixed.set(`${baseKeys[0]}#n2`, { texture: fallback });
    const ready3 = readyTerrainSkipKeys(entriesMixed, fallback);
    expect(ready3.has(baseKeys[0])).toBe(false);
  });
});
