import { describe, expect, it } from 'vitest';
import {
  CASING_EMBED_M,
  DEFAULT_SEGMENTS,
  M_PER_DEG_LAT,
  boreholeLocalOffset,
  boreholeRing,
  boreholesCentroid,
  buildCasingColumns,
  buildStrataColumns,
  metersPerDegLon,
  nearestBorehole,
  strataLegend,
  validateBoreholes,
  type Borehole,
  type Stratum,
} from '../../src/analysis/BoreholeStrata';

const SITE = { lon: 114.3, lat: 30.54 };
const S = (name: string, topM: number, bottomM: number, color: readonly [number, number, number], lithology?: string): Stratum => ({ name, topM, bottomM, color, lithology });
const B = (id: string, dLonM: number, dLatM: number, strata: Stratum[], groundHeightM = 0): Borehole => ({
  id,
  lon: SITE.lon + dLonM / metersPerDegLon(SITE.lat),
  lat: SITE.lat + dLatM / M_PER_DEG_LAT,
  groundHeightM,
  strata,
});
const STRATA_A = [
  S('填土', 0, 2.5, [0.55, 0.4, 0.25]),
  S('粉质黏土', 2.5, 9, [0.72, 0.55, 0.3], '可塑'),
  S('淤泥质土', 9, 15, [0.35, 0.45, 0.5]),
  S('中砂', 15, 24, [0.85, 0.75, 0.4]),
  S('砂卵石', 24, 33, [0.6, 0.6, 0.6]),
  S('强风化泥岩', 33, 42, [0.45, 0.4, 0.35]),
  S('中风化泥岩', 42, 60, [0.25, 0.3, 0.3]),
];
const STRATA_B = STRATA_A.slice(0, 5).map((s, i, arr) => ({ ...s, bottomM: i === arr.length - 1 ? 40 : s.bottomM }));
const BOREHOLES: Borehole[] = [
  B('ZK-01', -150, -120, STRATA_A),
  B('ZK-02', 0, -120, STRATA_B, 4),
  B('ZK-03', 150, -120, STRATA_A.slice(0, 6)),
  B('ZK-04', -150, 120, STRATA_B),
  B('ZK-05', 0, 120, STRATA_A),
  B('ZK-06', 150, 120, STRATA_A.slice(0, 6)),
];

describe('buildStrataColumns — 层数与厚度守恒', () => {
  it('每口井每层一个柱，顺序 = 井序 × 层序；heightM = 层厚、baseHeightM = 地面 − 层底埋深', () => {
    const cols = buildStrataColumns(BOREHOLES, 5);
    expect(cols.length).toBe(BOREHOLES.reduce((s, b) => s + b.strata.length, 0));
    expect(cols.length).toBe(36); // 7 + 5 + 6 + 5 + 7 + 6
    let k = 0;
    BOREHOLES.forEach((b, bi) => {
      b.strata.forEach((s, si) => {
        const c = cols[k++];
        expect(c.boreholeId).toBe(b.id);
        expect(c.boreholeIndex).toBe(bi);
        expect(c.stratumIndex).toBe(si);
        expect(c.name).toBe(s.name);
        expect(c.heightM).toBeCloseTo(s.bottomM - s.topM, 12);
        expect(c.thicknessM).toBe(c.heightM);
        expect(c.baseHeightM).toBeCloseTo((b.groundHeightM ?? 0) - s.bottomM, 12);
        expect(c.baseHeightM + c.heightM).toBeCloseTo((b.groundHeightM ?? 0) - s.topM, 12);
        expect(c.topDepthM).toBeCloseTo(s.topM, 12);
        expect(c.bottomDepthM).toBeCloseTo(s.bottomM, 12);
        expect(Array.from(c.color)).toEqual(Array.from(s.color));
      });
    });
    // 第一层顶板 = 地面；最深层底板 = 地面 − 总厚度
    const zk1 = cols.filter((c) => c.boreholeId === 'ZK-01');
    expect(zk1[0].baseHeightM + zk1[0].heightM).toBe(0);
    expect(zk1[zk1.length - 1].baseHeightM).toBe(-60);
    const zk2 = cols.filter((c) => c.boreholeId === 'ZK-02');
    expect(zk2[0].baseHeightM + zk2[0].heightM).toBe(4);
    expect(zk2[zk2.length - 1].baseHeightM).toBe(4 - 40);
  });

  it('环：segments 个点、不闭合、各点到井心距离 ≈ 半径、逆时针', () => {
    const cols = buildStrataColumns(BOREHOLES, 6, { segments: 16 });
    const c = cols[0];
    expect(c.ring.length).toBe(16);
    expect(c.ring[0]).not.toEqual(c.ring[15]);
    const mLon = metersPerDegLon(c.center.lat);
    let area2 = 0;
    for (let i = 0; i < 16; i++) {
      const p = c.ring[i];
      const dx = (p.lon - c.center.lon) * mLon;
      const dy = (p.lat - c.center.lat) * M_PER_DEG_LAT;
      expect(Math.abs(Math.hypot(dx, dy) - 6)).toBeLessThan(0.01);
      const q = c.ring[(i + 1) % 16];
      const ex = (q.lon - c.center.lon) * mLon;
      const ey = (q.lat - c.center.lat) * M_PER_DEG_LAT;
      area2 += dx * ey - ex * dy;
    }
    expect(area2).toBeGreaterThan(0);
    // 缺省 12 边形
    expect(buildStrataColumns(BOREHOLES, 5)[3].ring.length).toBe(DEFAULT_SEGMENTS);
    expect(DEFAULT_SEGMENTS).toBe(12);
  });

  it('倾角：层界沿倾向平移 s·tan(dip) 并按地表截断——与独立复算逐项一致', () => {
    const origin = boreholesCentroid(BOREHOLES);
    /** 独立复算：每井按几何算 shift，再按「层底高于地面省略 / 顶板钳到地面」截断。 */
    const expected = (dipDeg: number, dipAzDeg: number) => {
      const list: Array<{ id: string; si: number; top: number; bottom: number }> = [];
      const az = (dipAzDeg * Math.PI) / 180;
      for (const b of BOREHOLES) {
        const { eastM, northM } = boreholeLocalOffset(b, origin);
        const shift = (eastM * Math.sin(az) + northM * Math.cos(az)) * Math.tan((dipDeg * Math.PI) / 180);
        b.strata.forEach((st, si) => {
          const top = si === 0 ? 0 : st.topM + shift;
          const bottom = st.bottomM + shift;
          if (bottom <= 0) return;
          list.push({ id: b.id, si, top: Math.max(0, top), bottom });
        });
      }
      return list;
    };
    for (const [dipDeg, az] of [[10, 90], [6, 135], [12, 90], [3, 200]] as const) {
      const exp = expected(dipDeg, az);
      const dip = buildStrataColumns(BOREHOLES, 5, { dipDeg, dipAzimuthDeg: az });
      expect(dip.map((c) => `${c.boreholeId}#${c.stratumIndex}`)).toEqual(exp.map((e) => `${e.id}#${e.si}`));
      for (let k = 0; k < exp.length; k++) {
        expect(dip[k].topDepthM).toBeCloseTo(exp[k].top, 9);
        expect(dip[k].bottomDepthM).toBeCloseTo(exp[k].bottom, 9);
        expect(dip[k].thicknessM).toBeCloseTo(exp[k].bottom - exp[k].top, 9);
        expect(dip[k].heightM).toBe(dip[k].thicknessM);
      }
    }
    // 同一层的层顶：下倾侧（东）比上倾侧（西）深；倾向 270°（西）与 90°（东）互为镜像
    const flat = buildStrataColumns(BOREHOLES, 5);
    const dip = buildStrataColumns(BOREHOLES, 5, { dipDeg: 10, dipAzimuthDeg: 90 });
    const westDip = buildStrataColumns(BOREHOLES, 5, { dipDeg: 10, dipAzimuthDeg: 270 });
    const flat3 = flat.find((c) => c.boreholeId === 'ZK-03' && c.stratumIndex === 2)!;
    const east = dip.find((c) => c.boreholeId === 'ZK-03' && c.stratumIndex === 2)!;
    expect(east.topDepthM).toBeCloseTo(flat3.topDepthM + 150 * Math.tan((10 * Math.PI) / 180), 9);
    expect(east.midHeightM).toBeLessThan(flat3.midHeightM);
    // 镜像比较取最深层（两种倾向下都在地表以下，不会被省略）
    const flat5 = flat.find((c) => c.boreholeId === 'ZK-03' && c.stratumIndex === 5)!;
    const east5 = dip.find((c) => c.boreholeId === 'ZK-03' && c.stratumIndex === 5)!;
    const e5 = westDip.find((c) => c.boreholeId === 'ZK-03' && c.stratumIndex === 5)!;
    expect(e5.topDepthM - flat5.topDepthM).toBeCloseTo(-(east5.topDepthM - flat5.topDepthM), 9);
    expect(e5.thicknessM).toBeCloseTo(flat5.thicknessM, 9);
    expect(east.ring).toEqual(flat3.ring);
  });

  it('上倾侧按地表截断：无负厚度、无层底高于地面的柱、最上留存层顶板 = 地面', () => {
    for (const [dipDeg, az] of [[6, 135], [12, 90]] as const) {
      const dip = buildStrataColumns(BOREHOLES, 5, { dipDeg, dipAzimuthDeg: az });
      for (const c of dip) {
        expect(c.thicknessM).toBeGreaterThan(0);
        expect(c.bottomDepthM).toBeGreaterThan(0);            // 层底不高于地面
        expect(c.baseHeightM).toBeLessThan(BOREHOLES[c.boreholeIndex].groundHeightM ?? 0);
        expect(c.topDepthM).toBeGreaterThanOrEqual(0);
      }
      for (const b of BOREHOLES) {
        const mine = dip.filter((c) => c.boreholeId === b.id);
        expect(mine.length).toBeGreaterThan(0);
        expect(mine[0].topDepthM).toBe(0);                     // 出露层顶板 = 地面
        expect(mine[0].baseHeightM + mine[0].heightM).toBe(b.groundHeightM ?? 0);
      }
    }
    // 检查方实测用例 1：6° / 135°，ZK-04（s = −150·sin135° + 120·cos135° = −190.9 m，shift = −20.07 m；本 spec 的 ZK-04 用
    // STRATA_B = 填土 0–2.5 / 粉质黏土 2.5–9 / 淤泥质土 9–15 / 中砂 15–24 / 砂卵石 24–40）：层 0–2（底 ≤ 15 m）整层高于地面 → 省略
    // （不再出现底 −17.57 m 的负厚度柱）；中砂 15–24 → −5.07..3.93 截成 0..3.93；砂卵石 24–40 → 3.93..19.93 守恒
    const d6 = buildStrataColumns(BOREHOLES, 5, { dipDeg: 6, dipAzimuthDeg: 135 });
    const zk4 = d6.filter((c) => c.boreholeId === 'ZK-04');
    expect(zk4.map((c) => c.stratumIndex)).toEqual([3, 4]);
    expect(zk4[0].topDepthM).toBe(0);
    const sZk4 = -150 * Math.sin((135 * Math.PI) / 180) + 120 * Math.cos((135 * Math.PI) / 180);
    expect(sZk4).toBeCloseTo(-190.92, 2);
    expect(zk4[0].bottomDepthM).toBeCloseTo(24 + sZk4 * Math.tan((6 * Math.PI) / 180), 9);
    expect(zk4[0].thicknessM).toBeCloseTo(zk4[0].bottomDepthM, 12);
    expect(zk4[0].tableThicknessM).toBe(9);
    expect(zk4[1].thicknessM).toBeCloseTo(16, 9);              // 完全在地下 → 层厚守恒
    expect(zk4[1].topDepthM).toBeCloseTo(zk4[0].bottomDepthM, 9);
    // 检查方实测用例 2：12° / 90°，ZK-01（西，shift = −150·tan12° = −31.88 m）：层 0–3（底 ≤ 24 m）全部省略，
    // 砂卵石 24–33 截成 0..1.12；ZK-03（东，shift = +31.88 m）表层 0..34.38（下倾侧表层加厚、深层守恒）
    const d12 = buildStrataColumns(BOREHOLES, 5, { dipDeg: 12, dipAzimuthDeg: 90 });
    const zk1 = d12.filter((c) => c.boreholeId === 'ZK-01');
    expect(zk1.map((c) => c.stratumIndex)).toEqual([4, 5, 6]);
    expect(zk1[0].name).toBe('砂卵石');
    expect(zk1[0].topDepthM).toBe(0);
    expect(zk1[0].bottomDepthM).toBeCloseTo(33 - 150 * Math.tan((12 * Math.PI) / 180), 9);
    expect(zk1[1].thicknessM).toBeCloseTo(9, 9);
    expect(zk1[2].thicknessM).toBeCloseTo(18, 9);
    const zk3 = d12.filter((c) => c.boreholeId === 'ZK-03');
    expect(zk3[0].stratumIndex).toBe(0);
    expect(zk3[0].topDepthM).toBe(0);
    expect(zk3[0].bottomDepthM).toBeCloseTo(2.5 + 150 * Math.tan((12 * Math.PI) / 180), 9);
    for (const c of zk3.slice(1)) expect(c.thicknessM).toBeCloseTo(c.tableThicknessM, 9);
  });

  it('下倾侧不变：表层顶板 = 地面、厚度 = 表列 + shift；深层上下界同步平移、层厚守恒', () => {
    const flat = buildStrataColumns(BOREHOLES, 5);
    const dip = buildStrataColumns(BOREHOLES, 5, { dipDeg: 6, dipAzimuthDeg: 135 });
    const origin = boreholesCentroid(BOREHOLES);
    // 倾向 135°（东南）的下倾侧 = ZK-03 / ZK-06（东 + 南）
    for (const id of ['ZK-03', 'ZK-06']) {
      const b = BOREHOLES.find((x) => x.id === id)!;
      const { eastM, northM } = boreholeLocalOffset(b, origin);
      const shift = (eastM * Math.sin((135 * Math.PI) / 180) + northM * Math.cos((135 * Math.PI) / 180)) * Math.tan((6 * Math.PI) / 180);
      expect(shift).toBeGreaterThan(0);
      const mine = dip.filter((c) => c.boreholeId === id);
      const fl = flat.filter((c) => c.boreholeId === id);
      expect(mine.map((c) => c.stratumIndex)).toEqual(fl.map((c) => c.stratumIndex));
      expect(mine.length).toBe(b.strata.length);                // 下倾侧不省略任何层
      expect(mine[0].topDepthM).toBe(0);
      expect(mine[0].bottomDepthM).toBeCloseTo(b.strata[0].bottomM + shift, 9);
      for (let k = 1; k < mine.length; k++) {
        expect(mine[k].topDepthM).toBeCloseTo(fl[k].topDepthM + shift, 9);
        expect(mine[k].bottomDepthM).toBeCloseTo(fl[k].bottomDepthM + shift, 9);
        expect(mine[k].thicknessM).toBeCloseTo(fl[k].thicknessM, 9);
      }
    }
  });

  it('倾角 0：与不传倾角逐位相同，且与表列逐项相同（顶 / 底 / 厚）', () => {
    const a = JSON.stringify(buildStrataColumns(BOREHOLES, 5, { dipDeg: 0, dipAzimuthDeg: 135 }));
    const b = JSON.stringify(buildStrataColumns(BOREHOLES, 5));
    expect(a).toBe(b);
    const flat = buildStrataColumns(BOREHOLES, 5, { dipDeg: 0 });
    for (const c of flat) {
      const st = BOREHOLES[c.boreholeIndex].strata[c.stratumIndex];
      expect(c.topDepthM).toBe(st.topM);
      expect(c.bottomDepthM).toBe(st.bottomM);
      expect(c.thicknessM).toBe(st.bottomM - st.topM);
      expect(c.tableThicknessM).toBe(c.thicknessM);
    }
    expect(flat.length).toBe(36);
  });

  it('确定性：两次调用逐位相同', () => {
    const a = JSON.stringify(buildStrataColumns(BOREHOLES, 5, { dipDeg: 5, dipAzimuthDeg: 135 }));
    const b = JSON.stringify(buildStrataColumns(BOREHOLES, 5, { dipDeg: 5, dipAzimuthDeg: 135 }));
    expect(a).toBe(b);
  });
});

describe('buildCasingColumns / strataLegend / nearestBorehole', () => {
  it('套管：自地面下 CASING_EMBED_M 到地面上 casingHeight（缺省 6，逐井可覆盖）', () => {
    const casings = buildCasingColumns(BOREHOLES, 5, undefined, 6);
    expect(casings.length).toBe(6);
    const c2 = casings[1];
    expect(c2.boreholeId).toBe('ZK-02');
    expect(c2.baseHeightM).toBe(4 - CASING_EMBED_M);
    expect(c2.heightM).toBe(6 + CASING_EMBED_M);
    expect(c2.topHeightM).toBe(10);
    expect(c2.ring.length).toBe(DEFAULT_SEGMENTS);
    // 套管半径缺省 = 地层柱半径 × 0.25
    const mLon = metersPerDegLon(c2.center.lat);
    const r = Math.hypot((c2.ring[0].lon - c2.center.lon) * mLon, (c2.ring[0].lat - c2.center.lat) * M_PER_DEG_LAT);
    expect(r).toBeCloseTo(1.25, 9);
    const custom = buildCasingColumns([...BOREHOLES, { ...B('ZK-07', 300, 0, STRATA_A.slice(0, 5)), casingHeightM: 12 }], 5, 0.8, 6);
    expect(custom[6].heightM).toBe(12 + CASING_EMBED_M);
    expect(custom[0].heightM).toBe(6 + CASING_EMBED_M);
  });

  it('图例：按层名去重、首现顺序、井数与埋深范围', () => {
    const legend = strataLegend(BOREHOLES);
    expect(legend.map((l) => l.name)).toEqual(['填土', '粉质黏土', '淤泥质土', '中砂', '砂卵石', '强风化泥岩', '中风化泥岩']);
    const sand = legend.find((l) => l.name === '中砂')!;
    expect(sand.wells).toBe(6);
    expect(sand.minTopDepthM).toBe(15);
    expect(sand.maxBottomDepthM).toBe(24);
    const rock = legend.find((l) => l.name === '中风化泥岩')!;
    expect(rock.wells).toBe(2); // 只有 ZK-01 / ZK-05 打到中风化
    expect(Array.from(rock.color)).toEqual([0.25, 0.3, 0.3]);
  });

  it('nearestBorehole：按地表距离取最近井（米）', () => {
    const p = B('x', 20, -110, STRATA_A);
    const n = nearestBorehole(BOREHOLES, p.lon, p.lat)!;
    expect(n.index).toBe(1);
    // 经纬度往返（度 → 米用各自纬度的 cos）带来 ~1e-4 m 误差
    expect(n.distanceM).toBeCloseTo(Math.hypot(20, 10), 3);
    expect(nearestBorehole(BOREHOLES, SITE.lon + 160 / metersPerDegLon(SITE.lat), SITE.lat + 125 / M_PER_DEG_LAT)!.index).toBe(5);
    expect(nearestBorehole([], SITE.lon, SITE.lat)).toBeNull();
  });

  it('boreholesCentroid / boreholeLocalOffset / metersPerDegLon', () => {
    const c = boreholesCentroid(BOREHOLES);
    expect(c.lon).toBeCloseTo(SITE.lon, 12);
    expect(c.lat).toBeCloseTo(SITE.lat, 12);
    const o = boreholeLocalOffset(BOREHOLES[2], c);
    expect(o.eastM).toBeCloseTo(150, 6);
    expect(o.northM).toBeCloseTo(-120, 6);
    expect(metersPerDegLon(0)).toBe(111320);
    expect(metersPerDegLon(30)).toBeCloseTo(111320 * Math.cos((30 * Math.PI) / 180), 12);
  });
});

describe('validateBoreholes — 非法入参抛错', () => {
  it('结构 / 连续性 / 数值', () => {
    expect(() => validateBoreholes([])).toThrow(TypeError);
    expect(() => validateBoreholes(null as unknown as Borehole[])).toThrow(TypeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], id: '' }])).toThrow(TypeError);
    expect(() => validateBoreholes([BOREHOLES[0], { ...BOREHOLES[1], id: 'ZK-01' }])).toThrow(RangeError); // 重复 id
    expect(() => validateBoreholes([{ ...BOREHOLES[0], strata: [] }])).toThrow(TypeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], strata: [S('a', 1, 3, [1, 1, 1])] }])).toThrow(RangeError); // 不从 0 起
    expect(() => validateBoreholes([{ ...BOREHOLES[0], strata: [S('a', 0, 3, [1, 1, 1]), S('b', 4, 6, [1, 1, 1])] }])).toThrow(RangeError); // 不连续
    expect(() => validateBoreholes([{ ...BOREHOLES[0], strata: [S('a', 0, 0, [1, 1, 1])] }])).toThrow(RangeError); // 零厚
    expect(() => validateBoreholes([{ ...BOREHOLES[0], strata: [S('a', 3, 1, [1, 1, 1])] }])).toThrow(RangeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], strata: [S('a', 0, 1, [1, 2] as unknown as readonly [number, number, number])] }])).toThrow(TypeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], strata: [S('a', 0, 1, [1, 2, 3, 4] as unknown as readonly [number, number, number])] }])).toThrow(TypeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], strata: [S('a', 0, 1, [1, 2, 1.5])] }])).toThrow(RangeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], lon: Number.NaN }])).toThrow(RangeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], lat: 95 }])).toThrow(RangeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], strata: [{ ...STRATA_A[0], name: '' }] }])).toThrow(TypeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], groundHeightM: Number.NaN }])).toThrow(RangeError);
    expect(() => validateBoreholes([{ ...BOREHOLES[0], casingHeightM: -1 }])).toThrow(RangeError);
  });

  it('buildStrataColumns / boreholeRing 的参数校验', () => {
    expect(() => buildStrataColumns(BOREHOLES, 0)).toThrow(RangeError);
    expect(() => buildStrataColumns(BOREHOLES, 5, { segments: 2 })).toThrow(RangeError);
    expect(() => buildStrataColumns(BOREHOLES, 5, { segments: 129 })).toThrow(RangeError);
    expect(() => buildStrataColumns(BOREHOLES, 5, { segments: 7.5 })).toThrow(RangeError);
    expect(() => buildStrataColumns(BOREHOLES, 5, { dipDeg: 61 })).toThrow(RangeError);
    expect(() => buildStrataColumns(BOREHOLES, 5, { dipDeg: -1 })).toThrow(RangeError);
    expect(() => buildStrataColumns(BOREHOLES, 5, { dipAzimuthDeg: 361 })).toThrow(RangeError);
    expect(() => buildCasingColumns(BOREHOLES, 5, 0, -1)).toThrow(RangeError);
    expect(boreholeRing(SITE, 5)).toEqual(boreholeRing(SITE, 5, 12));
    expect(() => boreholeRing({ lon: Number.NaN, lat: 0 }, 5)).toThrow(RangeError);
    expect(() => boreholeRing(SITE, -1)).toThrow(RangeError);
    expect(() => boreholeRing(null as unknown as typeof SITE, 5)).toThrow(TypeError);
    expect(() => boreholesCentroid([])).toThrow(TypeError);
  });
});
