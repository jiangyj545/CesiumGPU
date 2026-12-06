import { describe, it, expect } from 'vitest';
import {
  frustumFootprintRays,
  footprintOnSphere,
  footprintOnTerrain,
  coverageUnion,
  ecefFromLonLatHeightM,
  lonLatHeightFromEcef,
  type LonLatHeight,
} from '../../src/analysis/CameraCoverage';

/**
 * CameraCoverage 回归测试（包 D1 · 126 页）。
 * 手算基准：3 km 高正俯视、fov 60°（作用于宽边）、aspect 16/9 →
 *   tan(fovy/2) = tan30°/1.7778 = 0.32476 → 宽 2·3000·0.57735 = 3464.1 m，高 2·3000·0.32476 = 1948.6 m，
 *   面积 6.750 km²。
 */
const WUHAN = { lon: 114.30, lat: 30.54, heightM: 3000 };
const A = 6378137;

function dist(a: LonLatHeight, b: LonLatHeight): number {
  const p = ecefFromLonLatHeightM(a.lon, a.lat, a.heightM, [0, 0, 0]);
  const q = ecefFromLonLatHeightM(b.lon, b.lat, b.heightM, [0, 0, 0]);
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
}

describe('frustumFootprintRays', () => {
  it('8 条边界射线 + 中心，方向单位长度；视场角作用于宽边（16:9 → fovx = 60°、fovy ≈ 35.98°）', () => {
    const fr = frustumFootprintRays(WUHAN, 60, 16 / 9);
    expect(fr.rays.length).toBe(8);
    expect([[fr.rays[0].ndcX, fr.rays[0].ndcY], [fr.rays[1].ndcX, fr.rays[1].ndcY], [fr.rays[4].ndcX, fr.rays[4].ndcY], [fr.rays[7].ndcX, fr.rays[7].ndcY]])
      .toEqual([[-1, 1], [1, 1], [0, 1], [-1, 0]]);
    expect(fr.fovxDeg).toBeCloseTo(60, 9);
    expect(fr.fovyDeg).toBeCloseTo(35.98, 2);
    for (const r of [...fr.rays, fr.center]) {
      expect(Math.hypot(r.dir[0], r.dir[1], r.dir[2])).toBeCloseTo(1, 12);
      expect(r.origin).toEqual(fr.rays[0].origin);
    }
    // 射线原点 = 3 km 高的 ECEF：反算经纬高一致
    const back = lonLatHeightFromEcef(fr.rays[0].origin, { lon: 0, lat: 0, heightM: 0 });
    expect(back.lon).toBeCloseTo(114.30, 9);
    expect(back.lat).toBeCloseTo(30.54, 9);
    expect(back.heightM).toBeCloseTo(3000, 6);
  });

  it('竖屏 aspect < 1 时 fov 是纵向角：aspect 0.5 → fovy = 60°、fovx = 2·atan(tan30°·0.5) ≈ 32.2°', () => {
    const fr = frustumFootprintRays(WUHAN, 60, 0.5);
    expect(fr.fovyDeg).toBeCloseTo(60, 9);
    expect(fr.fovxDeg).toBeCloseTo((2 * Math.atan(Math.tan(Math.PI / 6) * 0.5) * 180) / Math.PI, 9);
  });

  it('正俯视中心射线指向地心（与位置向量反向）；heading 0 时上边中点朝北', () => {
    const fr = frustumFootprintRays(WUHAN, 60, 16 / 9);
    const o = fr.center.origin;
    const dot = o[0] * fr.center.dir[0] + o[1] * fr.center.dir[1] + o[2] * fr.center.dir[2];
    expect(dot).toBeLessThan(0);
    // 大地法线不过地心（30.5°N 偏 0.19°）：中心射线与 −位置向量夹角 < 0.2°
    expect((dot + Math.hypot(o[0], o[1], o[2])) / Math.hypot(o[0], o[1], o[2])).toBeLessThan(6e-5);
    const c = fr.center.dir, top = fr.rays[4].dir;
    // 朝上（北）的射线在 ENU 的北分量上更大：这里用与 up 的夹角验证它在中心射线的「上方」
    const sep = Math.acos(Math.min(1, Math.max(-1, c[0] * top[0] + c[1] * top[1] + c[2] * top[2])));
    expect(sep).toBeCloseTo(Math.atan(0.32476), 6);
  });
});

describe('footprintOnSphere', () => {
  it('3 km 正俯视：上边宽 3464.1 m、侧边高 1948.6 m，面积 6.750 km²，地面距离 ≈ 0', () => {
    const fp = footprintOnSphere(WUHAN, 60, 16 / 9);
    expect(fp.valid).toBe(true);
    expect(fp.corners.every((c) => c !== null)).toBe(true);
    expect(dist(fp.corners[0]!, fp.corners[1]!)).toBeCloseTo(3464.1, 0);
    expect(dist(fp.corners[0]!, fp.corners[3]!)).toBeCloseTo(1948.6, 0);
    expect(fp.areaM2 / 1e6).toBeCloseTo(6.750, 2);
    expect(fp.groundRangeM).toBeLessThan(5);
    expect(fp.slantRangeM).toBeCloseTo(3000, 5);
    expect(fp.center!.lat).toBeCloseTo(30.54, 9);
    expect(fp.center!.lon).toBeCloseTo(114.30, 9);
    expect(fp.center!.heightM).toBeCloseTo(0, 6);
    expect(fp.boundary.length).toBe(8);
  });

  it('heading 90 + pitch −45：落点在正东，地面距离 ≈ 3000 m；pitch −30 ≈ 3000·tan60° = 5196 m', () => {
    const e = footprintOnSphere({ ...WUHAN, headingDeg: 90, pitchDeg: -45 }, 30, 16 / 9);
    expect(e.valid).toBe(true);
    expect(e.center!.lon).toBeGreaterThan(114.30);
    expect(Math.abs(e.center!.lat - 30.54)).toBeLessThan(0.002);
    expect(e.groundRangeM).toBeGreaterThan(3000);
    expect(e.groundRangeM).toBeLessThan(3100);
    const f = footprintOnSphere({ ...WUHAN, headingDeg: 0, pitchDeg: -30 }, 30, 16 / 9);
    expect(f.center!.lat).toBeGreaterThan(30.54);
    expect(f.groundRangeM).toBeGreaterThan(5196);
    expect(f.groundRangeM).toBeLessThan(5400);
  });

  it('视线越过地平线：顶边出射 → valid = false，对应角点为 null', () => {
    const fp = footprintOnSphere({ ...WUHAN, pitchDeg: -5 }, 60, 16 / 9);
    expect(fp.valid).toBe(false);
    expect(fp.corners.filter((c) => c === null).length).toBe(2);
    expect(fp.boundary.length).toBe(5); // TL / 上边中点 / TR 三条未命中
  });
});

describe('footprintOnTerrain', () => {
  it('常高 500 m 地形：正俯视足迹按 2.5 km 高缩放 → 上边宽 2886.8 m', () => {
    const fp = footprintOnTerrain(WUHAN, 60, 16 / 9, () => 500);
    expect(fp.valid).toBe(true);
    // 引擎高程是相似缩放（h=500 面比大地高 500 m 低 0.47 m）+ 地球曲率 0.19 m → 宽 0.75 m
    expect(Math.abs(dist(fp.corners[0]!, fp.corners[1]!) - 2886.75)).toBeLessThan(1.5);
    expect(fp.center!.heightM).toBeCloseTo(500, 6);
  });

  it('平地 0 m 与椭球结果一致；东高西低斜坡上各角点高程 = 采样函数在角点处的值', () => {
    const sphere = footprintOnSphere(WUHAN, 60, 16 / 9);
    const flat = footprintOnTerrain(WUHAN, 60, 16 / 9, () => 0);
    expect(dist(flat.center!, sphere.center!)).toBeLessThan(1e-6);
    // 5% 坡度（定点迭代对缓坡收敛）：每 0.001° 经差 95.7 m 升 4.8 m
    const slope = (lon: number) => Math.max(0, (lon - 114.29) * 95_700 * 0.05);
    const sl = footprintOnTerrain(WUHAN, 60, 16 / 9, slope);
    for (const c of sl.corners) {
      expect(Math.abs(c!.heightM - slope(c!.lon))).toBeLessThan(0.5);
    }
    // 地面点高程 > 0 → 足迹整体比椭球面小
    expect(sl.areaM2).toBeLessThan(sphere.areaM2);
  });
});

describe('coverageUnion', () => {
  const single = footprintOnSphere(WUHAN, 60, 16 / 9);

  it('单足迹：栅格面积与解析 6.750 km² 一致（10 m 格 < 0.3%、缺省 25 m 格 < 1.2%）', () => {
    const fine = coverageUnion([single], 10);
    expect(fine.areaM2 / 1e6).toBeCloseTo(6.750, 1);
    expect(Math.abs(fine.areaM2 / single.areaM2 - 1)).toBeLessThan(0.003);
    const u = coverageUnion([single]);
    expect(Math.abs(u.areaM2 / single.areaM2 - 1)).toBeLessThan(0.012);
    expect(u.perFootprintM2[0]).toBe(u.areaM2);
    expect(u.overlapM2).toBe(0);
    expect(u.cover.length).toBe(u.nx * u.ny);
  });

  it('两个完全相同的机位：并集 = 单机位、重叠 = 单机位；相距 20 km 的两个：并集 = 之和、重叠 = 0', () => {
    const same = coverageUnion([single, footprintOnSphere(WUHAN, 60, 16 / 9)], 40);
    expect(same.areaM2 / same.perFootprintM2[0]).toBeCloseTo(1, 5);
    expect(same.overlapM2 / same.areaM2).toBeCloseTo(1, 5);
    const far = footprintOnSphere({ ...WUHAN, lon: 114.50 }, 60, 16 / 9);
    const two = coverageUnion([single, far], 40);
    expect(two.areaM2 / (two.perFootprintM2[0] + two.perFootprintM2[1])).toBeCloseTo(1, 4);
    expect(two.overlapM2 / two.areaM2).toBeLessThan(0.001);
  });

  it('同尺寸足迹东移半宽（≈ 50% 重叠）：并集 ≈ 1.5×、重叠 ≈ 0.5×（格网离散 < 3%）', () => {
    const shiftDeg = (3464.1 / 2) / (A * Math.cos((30.54 * Math.PI) / 180) * (Math.PI / 180));
    const east = footprintOnSphere({ ...WUHAN, lon: 114.30 + shiftDeg }, 60, 16 / 9);
    const u = coverageUnion([single, east], 20);
    const one = u.perFootprintM2[0];
    expect(u.areaM2 / one).toBeCloseTo(1.5, 1);
    expect(u.overlapM2 / one).toBeCloseTo(0.5, 1);
  });

  it('非法入参：空数组 / 格距 ≤ 0 / 全无效足迹 抛错', () => {
    expect(() => coverageUnion([])).toThrow(RangeError);
    expect(() => coverageUnion([single], 0)).toThrow(RangeError);
    expect(() => coverageUnion([single], NaN)).toThrow(RangeError);
    // 部分越出地平线的足迹按已命中的边界点参与（不抛错）；边界点 < 3 才抛
    const miss = footprintOnSphere({ ...WUHAN, pitchDeg: -5 }, 60, 16 / 9);
    expect(coverageUnion([miss, miss]).areaM2).toBeGreaterThan(0);
    expect(() => coverageUnion([{ ...miss, boundary: [] }])).toThrow(RangeError);
  });
});

describe('入参校验与确定性', () => {
  const bad = (fn: () => unknown) => expect(fn).toThrow();
  it('机位 / 视场 / 比例 / 采样函数非法时抛 RangeError / TypeError', () => {
    bad(() => frustumFootprintRays(null as never, 60, 1));
    bad(() => frustumFootprintRays({ ...WUHAN, lon: NaN }, 60, 1));
    bad(() => frustumFootprintRays(WUHAN, 0, 1));
    bad(() => frustumFootprintRays(WUHAN, 180, 1));
    bad(() => frustumFootprintRays(WUHAN, 60, -1));
    bad(() => footprintOnTerrain(WUHAN, 60, 1, undefined as never));
    expect(() => frustumFootprintRays('x' as never, 60, 1)).toThrow(TypeError);
  });

  it('两次调用逐位相同；footprintOnSphere 默认 pitch = −90（正俯视）', () => {
    const a = footprintOnSphere(WUHAN, 60, 16 / 9), b = footprintOnSphere(WUHAN, 60, 16 / 9);
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
    expect(a.pose.pitchDeg).toBe(-90);
    expect(a.pose.headingDeg).toBe(0);
  });
});
