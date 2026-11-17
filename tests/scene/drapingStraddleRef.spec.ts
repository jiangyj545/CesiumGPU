import { describe, expect, it } from 'vitest';
import { mercatorDrapingKey, mercatorDrapingRef } from '../../src/scene/Globe';
import { geographicTileBounds, webmercatorTileBounds } from '../../src/terrain/TerrainProvider';

/**
 * 第八案回归闸门（2026-10-30 竖条纹）：geographic 地形块 draping 参考瓦片
 * 解析。旧行为按"含块中心的单张 mercator 瓦片"取参考，但 mercator v 对
 * 纬度非线性——线性纬度的地理行在自己层级跨 1+ mercator 行（实测
 * 58-88%，越界达 ~0.28 行），越界顶点被 clamp-to-edge，把纹理边缘纹素
 * 行拉成实色竖条（中低空周期性竖条纹）。修复：straddle 块沿父链上溯到
 * 能完整覆盖经纬范围的最低 mercator 祖先（CesiumJS 覆盖优先语义）；
 * 不跨界的块保持自身层级零变化。
 */

/** 与 mercatorDrapingRef 相同的 mercator v（0=北，1=南）。 */
function mercV(latDeg: number): number {
  return (1 - Math.log(Math.tan(Math.PI / 4 + (latDeg * Math.PI) / 180 / 2)) / Math.PI) / 2;
}

/** 块在层级 L 是否被单张 mercator 瓦片完整覆盖（与实现同判据）。 */
function fitsAtLevel(
  r: { west: number; east: number; south: number; north: number },
  L: number
): boolean {
  const EPS = 1e-6;
  const uMin = (r.west + 180) / 360;
  const uMax = (r.east + 180) / 360;
  const vTop = mercV(r.north);
  const vBot = mercV(r.south);
  const n = 2 ** L;
  return (
    Math.floor(uMin * n + EPS) === Math.floor(uMax * n - EPS) &&
    Math.floor(vTop * n + EPS) === Math.floor(vBot * n - EPS)
  );
}

/** 顶点经纬度相对参考瓦片的 draping UV（镜像 _getTerrainGeometry 公式）。 */
function drapingUv(
  lon: number,
  lat: number,
  ref: { level: number; x: number; y: number }
): { u: number; v: number } {
  const mn = 2 ** ref.level;
  return {
    u: ((lon + 180) / 360) * mn - ref.x,
    v: mercV(lat) * mn - ref.y,
  };
}

describe('mercatorDrapingRef（第八案：straddle 块升级到最低覆盖祖先）', () => {
  it('闸门 1：有覆盖根瓦片的块 → 参考瓦片完整包含地理块（四边外扩判定）', () => {
    for (let z = 3; z <= 14; z++) {
      const cols = 2 ** (z + 1);
      const rows = 2 ** z;
      for (let i = 0; i < 48; i++) {
        // 确定性采样：含偶/奇列、各行带；极带（|lat|>85，独立极地拉伸域）除外
        const x = (i * 7 + 5) % cols;
        const y = (i * 11 + Math.floor(rows / 4)) % rows;
        const r = geographicTileBounds(z, x, y);
        if (Math.abs(r.north) > 85 || Math.abs(r.south) > 85) continue;
        if (!fitsAtLevel(r, 2)) continue; // z0/z1 级中心回退域，另行断言
        const ref = mercatorDrapingRef(z, r.west, r.east, r.south, r.north);
        const m = webmercatorTileBounds(ref.level, ref.x, ref.y);
        expect(m.west, `z${z}/${x}/${y} west`).toBeLessThanOrEqual(r.west + 1e-9);
        expect(m.east, `z${z}/${x}/${y} east`).toBeGreaterThanOrEqual(r.east - 1e-9);
        expect(m.south, `z${z}/${x}/${y} south`).toBeLessThanOrEqual(r.south + 1e-9);
        expect(m.north, `z${z}/${x}/${y} north`).toBeGreaterThanOrEqual(r.north - 1e-9);
      }
    }
  });

  it('闸门 2（竖条纹根因）：straddle 块四角 draping UV 全程 ∈ [0,1]（修前 v 越界 0.26）', () => {
    // 神农架 z11 目标块：修前参考 z11(1652,834)，v ∈ [0.67, 1.26] → clamp 拉丝
    const r = geographicTileBounds(11, 3305, 1382);
    const ref = mercatorDrapingRef(11, r.west, r.east, r.south, r.north);
    expect(ref.level).toBe(10); // 最低覆盖祖先（修前恒为自身层级 11）
    for (const [lon, lat] of [
      [r.west, r.north], [r.east, r.north], [r.west, r.south], [r.east, r.south],
    ] as const) {
      const { u, v } = drapingUv(lon, lat, ref);
      expect(u).toBeGreaterThanOrEqual(-1e-6);
      expect(u).toBeLessThanOrEqual(1 + 1e-6);
      expect(v).toBeGreaterThanOrEqual(-1e-6);
      expect(v).toBeLessThanOrEqual(1 + 1e-6);
    }
  });

  it('闸门 3（零回归）：自身层级已覆盖的块保持原层级（无分辨率损失）', () => {
    // z8/z10/z4 目标块：数值验证均在本层级单张 mercator 瓦片内
    // （u 恰为半列对齐，v 同行）——必须原层级返回。
    for (const [z, x, y] of [[8, 413, 172], [10, 1652, 691], [4, 25, 10]] as const) {
      const r = geographicTileBounds(z, x, y);
      expect(fitsAtLevel(r, z), `z${z}/${x}/${y} 前置：本层级应自覆盖`).toBe(true);
      const ref = mercatorDrapingRef(z, r.west, r.east, r.south, r.north);
      expect(ref.level, `z${z}/${x}/${y} 层级不变`).toBe(z);
    }
  });

  it('闸门 4：宽于根瓦片的块（z1 远景回退）→ 中心点回退，与 mercatorDrapingKey 一致', () => {
    const r = geographicTileBounds(1, 1, 0); // 90°×90°，无根瓦片可完整覆盖
    expect(fitsAtLevel(r, 2)).toBe(false);
    const ref = mercatorDrapingRef(1, r.west, r.east, r.south, r.north);
    const centre = mercatorDrapingKey(1, (r.west + r.east) / 2, (r.south + r.north) / 2);
    expect(ref.key).toBe(centre.key);
    expect(ref.level).toBe(2);
  });
});

/**
 * 第九案回归闸门（2026-10-31 神农架淡绿色块/条纹）。探针（case9_probe.json，
 * 64 块）实锤 refMerc 与 fit 判据输出 64/64 一致——降级不是扫描方向 bug，
 * 是网格定律：块在自己层级跨过的 mercator 行界 b 在 b/2^k 仍为整数的所有
 * 更粗层级上都是边界，故降级深度 = ν₂(b)+1（b=840=2³·105 → 降 4 层到 z7，
 * 即整行淡绿带；b=421/b=209 → 降 1 层）。任何"跨行接受"判据都会把最多
 * 半块面积重新 clamp 到纹理边缘（第八案条纹等量复发），所以最近覆盖语义
 * 在此正确；消除深降级须按行拆 2 段 sub-primitive（每段在自身层级被单瓦
 * 片覆盖，闸门 6 钉住可行性前提），留下一轮。
 * 交叉验证分布（探针 64 块）：降 0/1/2/3/4 层 = 25/16/11/5/7，与 ν₂ 几何
 * 分布（跨界块中 P(ν₂=k)=2^-(k+1)）同型。
 */
describe('mercatorDrapingRef（第九案：降级=ν₂ 网格定律 + 拆段可行性）', () => {
  it('闸门 5：探针同款神农架块 → 精确等于最近覆盖层级（既不过降也不欠降，UV 无 clamp）', () => {
    // [z,x,y, 期望层级, 该块在自己层级跨过的行界 b]——b = floor(vTop·2^z)+1
    // （vSpan<1 行的块恰跨一界；b·2^-k 为整数的层级都持续跨界）。
    const cases = [
      [11, 3331, 1373, 7, 840], // b=840=2³·105 → ν₂=3 → 降 4 层（探针 z7 行带）
      [11, 3330, 1370, 9, 842], // b=842=2·421 → ν₂=1 → 降 2 层（探针 z9）
      [11, 3332, 1380, 8, 836], // b=836=2²·209 → ν₂=2 → 降 3 层（探针 z8）
      [11, 3333, 1374, 11, 0],  // 自层级即覆盖（探针 ref z11，影像回退 z9 属加载侧）
    ] as const;
    const nu2 = (k: number): number => {
      let v = 0;
      while (k % 2 === 0) { k /= 2; v++; }
      return v;
    };
    for (const [z, x, y, wantLevel, b] of cases) {
      const r = geographicTileBounds(z, x, y);
      const ref = mercatorDrapingRef(z, r.west, r.east, r.south, r.north);
      expect(ref.level, `z${z}/${x}/${y} 最近覆盖层级`).toBe(wantLevel);
      // 不过降：更细一层必不覆盖（除非已在自身层级）
      if (ref.level < z) {
        expect(fitsAtLevel(r, ref.level + 1), `z${z}/${x}/${y} ref+1 应不覆盖`).toBe(false);
      }
      // ν₂ 定律交叉验证：期望层级 = z − (ν₂(b)+1)，b=0 表示自覆盖
      expect(ref.level, `z${z}/${x}/${y} ν₂ 定律`).toBe(b === 0 ? z : z - nu2(b) - 1);
      // 无 clamp：四角 draping UV ∈ [0,1]
      for (const [lon, lat] of [
        [r.west, r.north], [r.east, r.north], [r.west, r.south], [r.east, r.south],
      ] as const) {
        const { u, v } = drapingUv(lon, lat, ref);
        expect(u, `z${z}/${x}/${y} u`).toBeGreaterThanOrEqual(-1e-6);
        expect(u, `z${z}/${x}/${y} u`).toBeLessThanOrEqual(1 + 1e-6);
        expect(v, `z${z}/${x}/${y} v`).toBeGreaterThanOrEqual(-1e-6);
        expect(v, `z${z}/${x}/${y} v`).toBeLessThanOrEqual(1 + 1e-6);
      }
    }
  });

  it('闸门 6（拆段可行性前提）：|lat|≤60° 的块在自己层级跨 ≤1 条 mercator 行界——按行拆 2 段 sub-primitive 即可让每段在自身层级获得单瓦片覆盖', () => {
    for (let z = 3; z <= 14; z++) {
      const rows = 2 ** z;
      for (let i = 0; i < 64; i++) {
        const y = (i * 13 + Math.floor(rows / 3)) % rows;
        const r = geographicTileBounds(z, 5, y);
        if (r.north > 60 || r.south < -60) continue; // 极带纬向拉伸另行处理
        const EPS = 1e-6;
        const n = 2 ** z;
        const crossings =
          Math.floor(mercV(r.south) * n - EPS) - Math.floor(mercV(r.north) * n + EPS);
        expect(crossings, `z${z}/y${y} 跨行界数`).toBeLessThanOrEqual(1);
      }
    }
  });
});
