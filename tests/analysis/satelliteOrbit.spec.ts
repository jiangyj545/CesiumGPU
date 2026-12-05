import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  EARTH_MU_KM3_S2,
  EARTH_RADIUS_KM,
  J2000_UNIX_MS,
  orbitalPeriodSec,
  meanMotionRadPerSec,
  solveKeplerEquation,
  propagateKepler,
  j2SecularRates,
  secularElements,
  gmstRad,
  julianDateFromMs,
  j2000SecFromMs,
  msFromJ2000Sec,
  eciToEcef,
  ecefKmFromLonLatHeight,
  ecefToLonLatHeight,
  sunDirectionEci,
  computeSunlit,
  groundTrack,
  lookAngles,
  nextPasses,
  sampleSatellite,
  tleChecksum,
  tleLineChecksumValid,
  tleToElements,
  type OrbitalElements,
  type Vec3Km,
} from '../../src/analysis/SatelliteOrbit';

/**
 * SatelliteOrbit 卫星轨道推演回归测试（包 C）。
 *
 * 参考值来源：
 * - ISS 真实 TLE（CelesTrak，历元 2026-12-04T13:17 UTC）与 Wikipedia TLE 条目的 ISS 2008 历元样本；
 * - GMST：J2000.0 定义值 280.46061837°、Meeus《Astronomical Algorithms》例 12.a（1987-04-10 0h UT = 13h10m46.3668s）；
 * - 太阳：J2000 黄经 ≈ 280.37° → 赤纬 ≈ −23.0°，2000-03-20 春分点太阳 ≈ 春分点方向 (+X)；
 * - 几何：GEO 定点、切线弦角 = 半圆心角、近地点/远地点 = a(1∓e)。
 */

const DEG = Math.PI / 180;
const RAD = 180 / Math.PI;

/** CelesTrak ISS (ZARYA)，历元 2026-12-04 13:17 UT（两行各 69 列，校验位 7 / 6）。 */
const ISS_L1 = '1 25544U 98067A   26338.55351771  .00007806  00000+0  14599-3 0  9997';
const ISS_L2 = '2 25544  51.6304 176.9557 0007358  94.4444 265.7385 15.49715844598166';
/** Wikipedia TLE 条目样本（2008-09-20 历元，校验位 7 / 7）。 */
const WIKI_L1 = '1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927';
const WIKI_L2 = '2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537';

/** 示例页 116 写死的 TLE（与模块解析交叉验证，防止页面抄错列）。 */
const PAGE_116 = join(__dirname, '../../public/examples/116_satelliteOrbit.html');

function dot(a: Vec3Km, b: Vec3Km): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function cross(a: Vec3Km, b: Vec3Km): Vec3Km {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function norm(a: Vec3Km): number {
  return Math.sqrt(dot(a, a));
}

function makeElements(overrides: Partial<OrbitalElements> = {}): OrbitalElements {
  return {
    epochJ2000Sec: 0,
    semiMajorKm: 7000,
    ecc: 0,
    incDeg: 0,
    raanDeg: 0,
    argPerigeeDeg: 0,
    meanAnomaly0Deg: 0,
    ...overrides,
  };
}

describe('SatelliteOrbit · 轨道周期与守恒量', () => {
  it('圆轨道周期 T = 2π√(a³/μ)（±0.1%），ISS 半长轴对应 ≈ 92.9 min', () => {
    for (const a of [6600, 6796, 8000, 26560, 42164.17]) {
      const T = orbitalPeriodSec(a);
      const ref = 2 * Math.PI * Math.sqrt(a ** 3 / EARTH_MU_KM3_S2);
      expect(Math.abs(T - ref) / ref).toBeLessThan(1e-3);
    }
    expect(orbitalPeriodSec(6796) / 60).toBeCloseTo(92.9, 0);
    expect(meanMotionRadPerSec(42164.17) * 86164.0905).toBeCloseTo(2 * Math.PI, 5);
  });

  it('能量守恒（大偏心 e = 0.72，7.3 圈，相对偏差 < 1e-6）', () => {
    const el = makeElements({ semiMajorKm: 24500, ecc: 0.72, incDeg: 63.4, raanDeg: 120, argPerigeeDeg: 250, meanAnomaly0Deg: 40 });
    const s0 = propagateKepler(el, 0);
    const e0 = 0.5 * dot(s0.velEciKm, s0.velEciKm) - EARTH_MU_KM3_S2 / norm(s0.posEciKm);
    const T = orbitalPeriodSec(24500);
    for (let i = 1; i <= 200; i++) {
      const s = propagateKepler(el, (i / 200) * T * 7.3);
      const e = 0.5 * dot(s.velEciKm, s.velEciKm) - EARTH_MU_KM3_S2 / norm(s.posEciKm);
      expect(Math.abs(e - e0) / Math.abs(e0)).toBeLessThan(1e-6);
    }
  });

  it('角动量守恒（相对偏差 < 1e-6）且近/远地点地心距 = a(1∓e)', () => {
    const el = makeElements({ semiMajorKm: 24500, ecc: 0.72, incDeg: 63.4, raanDeg: 120, argPerigeeDeg: 250, meanAnomaly0Deg: 40 });
    const s0 = propagateKepler(el, 0);
    const H0 = norm(cross(s0.posEciKm, s0.velEciKm));
    const T = orbitalPeriodSec(24500);
    for (let i = 1; i <= 200; i++) {
      const s = propagateKepler(el, (i / 200) * T * 7.3);
      expect(Math.abs(norm(cross(s.posEciKm, s.velEciKm)) - H0) / H0).toBeLessThan(1e-6);
    }
    const per = propagateKepler({ ...el, meanAnomaly0Deg: 0 }, 0).posEciKm;
    const apo = propagateKepler({ ...el, meanAnomaly0Deg: 180 }, 0).posEciKm;
    expect(norm(per)).toBeCloseTo(24500 * 0.28, 6);
    expect(norm(apo)).toBeCloseTo(24500 * 1.72, 6);
  });

  it('同时刻传播确定性 + 近焦点 → ECI 旋转矩阵朝向', () => {
    const base = makeElements({ semiMajorKm: 8000, incDeg: 30 });
    const px = propagateKepler(base, 0).posEciKm;
    expect(px[0]).toBeCloseTo(8000, 9);
    expect(px[1]).toBeCloseTo(0, 9);
    expect(px[2]).toBeCloseTo(0, 9);
    const py = propagateKepler({ ...base, argPerigeeDeg: 90 }, 0).posEciKm;
    expect(py[0]).toBeCloseTo(0, 9);
    expect(py[1]).toBeCloseTo(8000 * Math.cos(30 * DEG), 9);
    expect(py[2]).toBeCloseTo(8000 * Math.sin(30 * DEG), 9);
    const pz = propagateKepler({ ...base, argPerigeeDeg: 90, incDeg: 90 }, 0).posEciKm;
    expect(pz[2]).toBeCloseTo(8000, 9);
    expect(pz[0]).toBeCloseTo(0, 9);
    expect(pz[1]).toBeCloseTo(0, 9);
    const pr = propagateKepler({ ...base, raanDeg: 90 }, 0).posEciKm;
    expect(pr[1]).toBeCloseTo(8000, 9);
    const a = propagateKepler(base, 12345.678).posEciKm;
    const b = propagateKepler(base, 12345.678).posEciKm;
    expect(a).toEqual(b);
  });
});

describe('SatelliteOrbit · 开普勒方程', () => {
  it('M = 0 → E = 0；M = π → E = π；M 接近 π 收敛', () => {
    expect(solveKeplerEquation(0, 0)).toBe(0);
    expect(solveKeplerEquation(0, 0.9)).toBeCloseTo(0, 12);
    expect(solveKeplerEquation(Math.PI, 0)).toBeCloseTo(Math.PI, 12);
    expect(solveKeplerEquation(Math.PI, 0.9)).toBeCloseTo(Math.PI, 12);
    for (const M of [Math.PI - 1e-9, Math.PI + 1e-9, Math.PI - 1e-3, Math.PI + 1e-3]) {
      for (const e of [0, 0.3, 0.8, 0.95, 0.999]) {
        const E = solveKeplerEquation(M, e);
        const Mw = ((M % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
        expect(Math.abs(E - e * Math.sin(E) - Mw)).toBeLessThan(1e-12);
        expect(E).toBeGreaterThanOrEqual(0);
        expect(E).toBeLessThan(2 * Math.PI);
      }
    }
  });

  it('大偏心（e → 1）牛顿 + 二分兜底：16000 组 (M, e) 残差 < 1e-9，E ∈ [0, 2π)', () => {
    for (const e of [0, 1e-6, 0.3, 0.7, 0.8, 0.9, 0.95, 0.999]) {
      for (let k = 0; k <= 2000; k++) {
        const M = (k / 2000) * 2 * Math.PI;
        const E = solveKeplerEquation(M, e);
        const Mw = M % (2 * Math.PI);
        expect(Math.abs(E - e * Math.sin(E) - Mw)).toBeLessThan(1e-9);
        expect(E).toBeGreaterThanOrEqual(0);
        expect(E).toBeLessThan(2 * Math.PI);
      }
    }
    // 负 M / 超 2π 的 M 先归一
    expect(solveKeplerEquation(-Math.PI / 2, 0.5)).toBeCloseTo(2 * Math.PI - solveKeplerEquation(Math.PI / 2, 0.5), 12);
    expect(solveKeplerEquation(5 * Math.PI, 0.3)).toBeCloseTo(solveKeplerEquation(Math.PI, 0.3), 12);
  });

  it('e ≥ 1 / NaN 抛 RangeError', () => {
    expect(() => solveKeplerEquation(1, 1)).toThrow(RangeError);
    expect(() => solveKeplerEquation(1, NaN)).toThrow(RangeError);
    expect(() => propagateKepler(makeElements({ semiMajorKm: -1 }), 0)).toThrow(RangeError);
    expect(() => propagateKepler(makeElements({ ecc: 1.2 }), 0)).toThrow(RangeError);
    expect(() => propagateKepler(makeElements({ raanDeg: NaN }), 0)).toThrow(RangeError);
    expect(() => propagateKepler(makeElements(), Infinity)).toThrow(RangeError);
  });
});

describe('SatelliteOrbit · TLE 解析', () => {
  it('校验位：真实 ISS TLE 两行 7 / 6、Wikipedia 样本 7 / 7，字母计 0', () => {
    expect(ISS_L1).toHaveLength(69);
    expect(ISS_L2).toHaveLength(69);
    expect(tleChecksum(ISS_L1.slice(0, -1))).toBe(7);
    expect(tleChecksum(ISS_L2.slice(0, -1))).toBe(6);
    expect(tleChecksum(WIKI_L1.slice(0, -1))).toBe(7);
    expect(tleChecksum(WIKI_L2.slice(0, -1))).toBe(7);
    expect(tleLineChecksumValid(ISS_L1)).toBe(true);
    expect(tleLineChecksumValid(ISS_L2)).toBe(true);
    expect(tleLineChecksumValid(ISS_L1 + '  \r\n')).toBe(true);
    // 字母（U / A）与 '+' 计 0：换成别的字母校验位不变
    expect(tleChecksum('1 25544U 98067C   26338')).toBe(tleChecksum('1 25544U 98067A   26338'));
    expect(tleChecksum(' 00000+0 ')).toBe(0);
    expect(tleChecksum(' -')).toBe(1);
  });

  it('校验位「字母计 0」对字母 ≥ B 的真实 TLE 有区分力（HST 90037B：若 B 计 11 则校验位会 +1）', () => {
    // 哈勃太空望远镜 HST 的国际编号 90037B（含字母 B）；下面两行按真实列宽构造，校验位由
    // tleChecksum 现算后拼回（本组为 6 / 9）。独立检查代理用 CelesTrak 真实 HST TLE 坐实
    // 「字母计 0」：A 按 10 起编号时 mod 10 仍为 0，无区分力；B 若按 11 计会使第 1 行校验位 +1。
    const HST_L1 = '1 20580U 90037B   24001.00000000  .00001000  00000-0  10000-3 0  9990';
    const hst1 = HST_L1.slice(0, 68) + String(tleChecksum(HST_L1.slice(0, 68)));
    expect(hst1).toHaveLength(69);
    expect(tleLineChecksumValid(hst1)).toBe(true);
    // 同一行把 B 换成 A：字母计 0 时校验位不变；若字母 10 起编号 A=10≡0 也不变，
    // 但 B=11≡1 会让校验位 +1。这里用「A vs B 校验位相同」证明字母一律计 0。
    const asA = hst1.slice(0, 68).replace('90037B', '90037A');
    expect(tleChecksum(asA)).toBe(tleChecksum(hst1.slice(0, 68)));
    // 反向：把 B 当数字 1 处理时校验位会差 1（证明本用例确实在检验字母规则）
    const bAsOne = hst1.slice(0, 68).replace('90037B', '900371');
    expect(tleChecksum(bAsOne)).toBe((tleChecksum(hst1.slice(0, 68)) + 1) % 10);
    // 第二行（纯数字）校验位自洽
    const HST_L2 = '2 20580  28.4700 123.4567 0002000 120.0000 240.0000 15.10000000567890';
    const hst2 = HST_L2.slice(0, 68) + String(tleChecksum(HST_L2.slice(0, 68)));
    expect(tleLineChecksumValid(hst2)).toBe(true);
    expect(() => tleToElements(hst1, hst2)).not.toThrow();
  });

  it('校验位错误 / 行号错误 / 行长不是 69 / 编号不一致 → 抛错', () => {
    expect(() => tleToElements(ISS_L1, ISS_L2.replace('51.6304', '51.6305'))).toThrow(/校验位/);
    expect(() => tleToElements(ISS_L1.replace('14599-3', '14599-4'), ISS_L2)).toThrow(/校验位/);
    expect(() => tleToElements(ISS_L1.replace(/^1/, '2'), ISS_L2)).toThrow(/行号/);
    expect(() => tleToElements(ISS_L1.slice(0, 60), ISS_L2)).toThrow(/69 列/);
    expect(() => tleToElements(ISS_L1.replace(/ {2,}/g, ' '), ISS_L2)).toThrow(/69 列/);
    // 卫星编号不同（改成 25545 并重算校验位 7）→ 「编号不一致」
    const otherSat = '2 25545  51.6304 176.9557 0007358  94.4444 265.7385 15.49715844598167';
    expect(tleChecksum(otherSat.slice(0, -1))).toBe(7);
    expect(() => tleToElements(ISS_L1, otherSat)).toThrow(/编号不一致/);
    expect(tleLineChecksumValid('')).toBe(false);
    expect(tleLineChecksumValid('1 25544U 98067A x')).toBe(false);
    expect(tleLineChecksumValid(ISS_L1.replace('9997', '9998'))).toBe(false);
    // 校验位正确但平运动为 0：仍须被「平运动为正」拦下（校验位按置 0 后重算 = 8）
    const zeroN = '2 25544  51.6304 176.9557 0007358  94.4444 265.7385 00.00000000598168';
    expect(tleChecksum(zeroN.slice(0, -1))).toBe(8);
    expect(() => tleToElements(ISS_L1, zeroN)).toThrow(/平运动/);
  });

  it('ISS 倾角 51.6° 解析 + 历元 + 半长轴由平运动反推', () => {
    const iss = tleToElements(ISS_L1, ISS_L2);
    expect(iss.incDeg).toBeCloseTo(51.6304, 9);
    expect(iss.incDeg).toBeGreaterThan(51.5);
    expect(iss.incDeg).toBeLessThan(51.7);
    expect(iss.raanDeg).toBeCloseTo(176.9557, 9);
    expect(iss.ecc).toBeCloseTo(0.0007358, 12);
    expect(iss.argPerigeeDeg).toBeCloseTo(94.4444, 9);
    expect(iss.meanAnomaly0Deg).toBeCloseTo(265.7385, 9);
    expect(iss.meanMotionRevPerDay).toBeCloseTo(15.49715844, 9);
    expect(iss.satNum).toBe('25544');
    expect(new Date(iss.epochMs).toISOString()).toBe('2026-12-04T13:17:03.930Z');
    expect(iss.epochJ2000Sec).toBe(j2000SecFromMs(iss.epochMs));
    // a = (μ / n²)^(1/3)：ISS ≈ 6796 km（高度 ≈ 418 km）
    expect(iss.semiMajorKm).toBeCloseTo(6796, 0);
    expect(orbitalPeriodSec(iss.semiMajorKm) / 60).toBeCloseTo(92.93, 1);
    const wiki = tleToElements(WIKI_L1, WIKI_L2);
    expect(wiki.incDeg).toBeCloseTo(51.6416, 9);
    expect(new Date(wiki.epochMs).toISOString().startsWith('2008-09-20')).toBe(true);
  });

  it('ISS 速度 ≈ 7.66 km/s，sampleSatellite 一站式采样自洽', () => {
    const iss = tleToElements(ISS_L1, ISS_L2);
    const s = sampleSatellite(iss, iss.epochJ2000Sec, { j2: true });
    expect(s.speedKmS).toBeGreaterThan(7.5);
    expect(s.speedKmS).toBeLessThan(7.8);
    expect(s.lla.heightKm).toBeGreaterThan(380);
    expect(s.lla.heightKm).toBeLessThan(460);
    expect(Math.abs(s.lla.latDeg)).toBeLessThanOrEqual(51.6304 + 0.2);
    expect(s.lla.lonDeg).toBeGreaterThanOrEqual(-180);
    expect(s.lla.lonDeg).toBeLessThan(180);
    expect(typeof s.sunlit).toBe('boolean');
    const back = ecefKmFromLonLatHeight(s.lla.lonDeg, s.lla.latDeg, s.lla.heightKm);
    expect(norm([back[0] - s.posEcefKm[0], back[1] - s.posEcefKm[1], back[2] - s.posEcefKm[2]])).toBeLessThan(1e-6);
    expect(s.posEcefNormalized.x * EARTH_RADIUS_KM).toBeCloseTo(s.posEcefKm[0], 9);
    expect(s.posEcefNormalized.y * EARTH_RADIUS_KM).toBeCloseTo(s.posEcefKm[1], 9);
    expect(s.posEcefNormalized.z * EARTH_RADIUS_KM).toBeCloseTo(s.posEcefKm[2], 9);
  });

  it('示例页 116 写死的 ISS TLE 能被解析（69 列 + 校验位），且与本文件常量逐字相同', () => {
    const html = readFileSync(PAGE_116, 'utf8');
    // 行 1 = "1 NNNNNU ..."（含分类字母），行 2 = "2 NNNNN  ..."；均为单引号字符串字面量
    const pageLines = [...html.matchAll(/'([12] \d{5}[UCS]? [^'\r\n]{60,})'/g)].map((m) => m[1]);
    expect(pageLines).toHaveLength(2);
    expect(pageLines[0]).toBe(ISS_L1);
    expect(pageLines[1]).toBe(ISS_L2);
    const el = tleToElements(pageLines[0], pageLines[1]);
    expect(el.incDeg).toBeCloseTo(51.6304, 9);
    expect(el.semiMajorKm).toBeCloseTo(6796, 0);
  });
});

describe('SatelliteOrbit · 时间 / GMST / 太阳', () => {
  it('GMST 与已知值 ±1e-4°：J2000.0 = 280.46061837°；1987-04-10 0h UT ≈ 197.693195°（Meeus 例 12.a）', () => {
    expect(gmstRad(0) * RAD).toBeCloseTo(280.46061837, 6);
    expect(julianDateFromMs(Date.UTC(1987, 3, 10))).toBe(2446895.5);
    const g = gmstRad(j2000SecFromMs(Date.UTC(1987, 3, 10))) * RAD;
    expect(Math.abs(g - 197.693195)).toBeLessThan(1e-4);
    // 恒星日速率：1 天后 GMST 前进 ≈ 360.9856°
    const g1 = gmstRad(86400) * RAD;
    expect(((g1 - 280.46061837) % 360 + 360) % 360).toBeCloseTo(360.98564736629 % 360, 5);
    expect(gmstRad(0)).toBeGreaterThanOrEqual(0);
    expect(gmstRad(0)).toBeLessThan(2 * Math.PI);
    expect(gmstRad(-123456.7)).toBeGreaterThanOrEqual(0);
    expect(gmstRad(-123456.7)).toBeLessThan(2 * Math.PI);
    expect(j2000SecFromMs(J2000_UNIX_MS)).toBe(0);
    expect(msFromJ2000Sec(0)).toBe(J2000_UNIX_MS);
    expect(j2000SecFromMs(msFromJ2000Sec(98765.432))).toBeCloseTo(98765.432, 6);
  });

  it('eciToEcef = Rz(gmst)：春分点方向在 ECEF 的经度 = −gmst', () => {
    const gmst = 1.234;
    const v = eciToEcef([1, 0, 0], gmst);
    expect(Math.hypot(v[0], v[1], v[2])).toBeCloseTo(1, 12);
    const lla = ecefToLonLatHeight([v[0] * EARTH_RADIUS_KM, v[1] * EARTH_RADIUS_KM, v[2] * EARTH_RADIUS_KM]);
    expect(lla.lonDeg).toBeCloseTo(-1.234 * RAD, 9);
    expect(lla.latDeg).toBeCloseTo(0, 9);
    expect(ecefToLonLatHeight(ecefKmFromLonLatHeight(114.3, 30.5, 0)).lonDeg).toBeCloseTo(114.3, 9);
    expect(ecefToLonLatHeight(ecefKmFromLonLatHeight(114.3, 30.5, 0)).latDeg).toBeCloseTo(30.5, 9);
    const out: Vec3Km = [0, 0, 0];
    expect(eciToEcef([0, 1, 0], 0, out)).toBe(out);
    expect(out).toEqual([0, 1, 0]);
  });

  it('太阳方向 ECI：J2000 赤纬 ≈ −23.0°；2000 年春分点太阳 ≈ +X；单位向量', () => {
    const s0 = sunDirectionEci(0);
    expect(norm(s0)).toBeCloseTo(1, 12);
    expect(Math.asin(s0[2]) * RAD).toBeCloseTo(-23.0, 0);
    // 2000-03-20 07:35 UT 春分点：n ≈ 78.816 天，太阳黄经 ≈ 0 → ECI +X
    const sEq = sunDirectionEci(78.816 * 86400);
    expect(sEq[0]).toBeCloseTo(1, 2);
    expect(Math.abs(sEq[1])).toBeLessThan(2e-3);
    expect(Math.abs(sEq[2])).toBeLessThan(2e-3);
    const out: Vec3Km = [0, 0, 0];
    expect(sunDirectionEci(0, out)).toBe(out);
  });

  it('日照判定：地影内为 0 / false（圆柱模型），向阳面与圆柱外为 1 / true', () => {
    const t = 1000 * 86400;
    const sun = sunDirectionEci(t);
    const scale = (k: number): Vec3Km => [sun[0] * k, sun[1] * k, sun[2] * k];
    expect(computeSunlit(scale(-7000), sun)).toBe(false); // 背日点
    expect(computeSunlit(scale(7000), sun)).toBe(true); // 向日点
    // 侧向（垂直太阳方向）7000 km 日照；地影圆柱侧面是边界：背日平面内到地影轴的距离
    // = 偏移量 × cos(太阳赤纬)——略小于 Re 在阴影、略大于 Re 日照
    const perp: Vec3Km = [-sun[1] * 7000, sun[0] * 7000, 0];
    expect(computeSunlit(perp, sun)).toBe(true);
    const anti = scale(-7000);
    const cosDecl = Math.hypot(sun[0], sun[1]);
    const makeEdge = (radiusKm: number): Vec3Km => [
      anti[0] - (sun[1] * radiusKm) / cosDecl,
      anti[1] + (sun[0] * radiusKm) / cosDecl,
      anti[2],
    ];
    expect(computeSunlit(makeEdge(EARTH_RADIUS_KM * 0.999), sun)).toBe(false);
    expect(computeSunlit(makeEdge(EARTH_RADIUS_KM * 1.001), sun)).toBe(true);
    // 自定义地球半径：圆柱半径 7000 km → 距轴 6999 在阴影、7001 日照；
    // 地影轴上（距轴 0）无论多远都在阴影（圆柱模型向背日方向无限延伸）
    expect(computeSunlit(makeEdge(6999), sun, 7000)).toBe(false);
    expect(computeSunlit(makeEdge(7001), sun, 7000)).toBe(true);
    expect(computeSunlit(scale(-30000), sun, 7000)).toBe(false);
    // 地影轴上 0–3000 km 全部在阴影
    for (let h = 0; h < 3000; h += 250) {
      expect(computeSunlit(scale(-(EARTH_RADIUS_KM + h)), sun)).toBe(false);
    }
    // groundTrack 的 sunlit 字段：背日点轨道（全阴影）为 0
    // 构造一条始终位于地影圆柱内的轨道不可行（轨道必过向阳面），改为逐点比对
    const el = makeElements({ semiMajorKm: 7000, incDeg: 30, raanDeg: 40, meanAnomaly0Deg: 10, epochJ2000Sec: t });
    const gt = groundTrack(el, t, t + 0.5 * orbitalPeriodSec(7000), 60);
    for (let i = 0; i < gt.t.length; i++) {
      const st = propagateKepler(el, gt.t[i]);
      expect(gt.sunlit[i]).toBe(computeSunlit(st.posEciKm, sunDirectionEci(gt.t[i])) ? 1 : 0);
    }
    let shadowCount = 0;
    for (let i = 0; i < gt.t.length; i++) shadowCount += gt.sunlit[i] === 0 ? 1 : 0;
    expect(shadowCount).toBeGreaterThan(0);
    expect(shadowCount).toBeLessThan(gt.t.length);
  });
});

describe('SatelliteOrbit · 星下点轨迹', () => {
  it('圆轨道高度近常数 ±2 km（赤道圆轨道逐点相等；近圆轨道地心距恒定）', () => {
    const eq = makeElements({ semiMajorKm: 7000 });
    const gt = groundTrack(eq, 0, 3 * orbitalPeriodSec(7000), 30);
    expect(gt.t.length).toBe(Math.floor((3 * orbitalPeriodSec(7000)) / 30) + 1);
    for (let i = 0; i < gt.t.length; i++) {
      expect(Math.abs(gt.heightKm[i] - 621.863)).toBeLessThan(0.01);
      expect(Math.abs(gt.latDeg[i])).toBeLessThan(1e-9);
    }
    expect(gt.t[0]).toBe(0);
    expect(gt.t[1] - gt.t[0]).toBe(30);
    const el = makeElements({ semiMajorKm: 6796, ecc: 1e-4, incDeg: 51.6, raanDeg: 176.9557, argPerigeeDeg: 94.4444, meanAnomaly0Deg: 265.7385 });
    const gtn = groundTrack(el, 0, orbitalPeriodSec(6796), 30);
    let rMin = Infinity;
    let rMax = -Infinity;
    for (let i = 0; i < gtn.t.length; i++) {
      const r = norm(propagateKepler(el, gtn.t[i]).posEciKm);
      rMin = Math.min(rMin, r);
      rMax = Math.max(rMax, r);
    }
    expect(rMax - rMin).toBeLessThan(2);
    expect(rMax - rMin).toBeGreaterThan(1.2);
    expect((rMin + rMax) / 2).toBeCloseTo(6796, 1);
  });

  it('星下点经度方向：顺行轨道自西向东（每步经度增量为正），逆行轨道向西', () => {
    const el = makeElements({ semiMajorKm: 6796, ecc: 1e-4, incDeg: 51.6, raanDeg: 176.9557, argPerigeeDeg: 94.4444, meanAnomaly0Deg: 265.7385 });
    const gt = groundTrack(el, 0, 0.9 * orbitalPeriodSec(6796), 30);
    let unwrapped = 0;
    let minStep = Infinity;
    for (let i = 1; i < gt.lonDeg.length; i++) {
      let d = gt.lonDeg[i] - gt.lonDeg[i - 1];
      if (d > 180) d -= 360;
      else if (d < -180) d += 360;
      unwrapped += d;
      minStep = Math.min(minStep, d);
    }
    expect(minStep).toBeGreaterThan(0);
    // 0.9 圈累计东移 ≈ 0.9×(360 − 22.5)（相位相关，给宽裕区间）
    expect(unwrapped).toBeGreaterThan(280);
    expect(unwrapped).toBeLessThan(330);
    const retro = groundTrack({ ...el, incDeg: 97.5 }, 0, 0.9 * orbitalPeriodSec(6796), 30);
    let unwrappedR = 0;
    let maxStepR = -Infinity;
    for (let i = 1; i < retro.lonDeg.length; i++) {
      let d = retro.lonDeg[i] - retro.lonDeg[i - 1];
      if (d > 180) d -= 360;
      else if (d < -180) d += 360;
      unwrappedR += d;
      maxStepR = Math.max(maxStepR, d);
    }
    expect(maxStepR).toBeLessThan(0);
    expect(unwrappedR).toBeLessThan(-300);
    // 纬度范围不超倾角（大地纬度略大于地心纬度）
    for (let i = 0; i < gt.latDeg.length; i++) {
      expect(Math.abs(gt.latDeg[i])).toBeLessThanOrEqual(51.6 + 0.25);
    }
    let latMax = 0;
    for (let i = 0; i < gt.latDeg.length; i++) latMax = Math.max(latMax, Math.abs(gt.latDeg[i]));
    expect(latMax).toBeGreaterThan(51.5);
  });

  it('GEO 定点：一天内星下点经度漂移 < 0.05°（GMST / 开普勒 / ECEF 链路自洽）', () => {
    const geo = makeElements({ semiMajorKm: 42164.17, incDeg: 0.001, meanAnomaly0Deg: 110 });
    const t0 = j2000SecFromMs(Date.UTC(2026, 11, 5));
    const gt = groundTrack(geo, t0, t0 + 86400, 60);
    let lonMin = Infinity;
    let lonMax = -Infinity;
    for (let i = 0; i < gt.lonDeg.length; i++) {
      lonMin = Math.min(lonMin, gt.lonDeg[i]);
      lonMax = Math.max(lonMax, gt.lonDeg[i]);
    }
    expect(lonMax - lonMin).toBeLessThan(0.05);
    expect(gt.heightKm[0]).toBeCloseTo(35786, 0);
  });

  it('J2 长期项：ISS RAAN 漂移 ≈ −5°/天；secularElements 与 propagateKepler(j2) 一致', () => {
    const iss = tleToElements(ISS_L1, ISS_L2);
    const rates = j2SecularRates(iss);
    const raanPerDay = (rates.raanDot * 86400) / DEG;
    expect(Math.abs(raanPerDay - -5.0)).toBeLessThan(0.5);
    const argpPerDay = (rates.argpDot * 86400) / DEG;
    expect(argpPerDay).toBeGreaterThan(3);
    expect(argpPerDay).toBeLessThan(5);
    const t1 = iss.epochJ2000Sec + 86400;
    const sec = secularElements(iss, t1);
    expect(sec.epochJ2000Sec).toBe(t1);
    expect(sec.raanDeg).toBeCloseTo(((iss.raanDeg + raanPerDay) % 360 + 360) % 360, 9);
    expect(sec.semiMajorKm).toBe(iss.semiMajorKm);
    expect(iss.epochJ2000Sec).not.toBe(t1); // 入参不变
    const a = propagateKepler(iss, t1, { j2: true });
    const b = propagateKepler(sec, t1);
    expect(norm([a.posEciKm[0] - b.posEciKm[0], a.posEciKm[1] - b.posEciKm[1], a.posEciKm[2] - b.posEciKm[2]])).toBeLessThan(1e-6);
    // 纯开普勒与 J2 一天后位置差 > 50 km（J2 确实生效）
    const c = propagateKepler(iss, t1);
    expect(norm([c.posEciKm[0] - a.posEciKm[0], c.posEciKm[1] - a.posEciKm[1], c.posEciKm[2] - a.posEciKm[2]])).toBeGreaterThan(50);
    // 太阳同步（i = 97.5°，a ≈ 7078 km）RAAN 漂移 ≈ +0.9856°/天（与太阳同步）
    const sso = makeElements({ semiMajorKm: 7078, ecc: 0.0012, incDeg: 97.5 });
    const ssoRate = (j2SecularRates(sso).raanDot * 86400) / DEG;
    expect(Math.abs(ssoRate - 0.9856)).toBeLessThan(0.1);
  });

  it('参数非法（t1 < t0、stepSec ≤ 0、NaN）抛 RangeError', () => {
    expect(() => groundTrack(makeElements(), 10, 0, 30)).toThrow(RangeError);
    expect(() => groundTrack(makeElements(), 0, 10, 0)).toThrow(RangeError);
    expect(() => groundTrack(makeElements(), 0, NaN, 30)).toThrow(RangeError);
    expect(() => groundTrack(makeElements(), 0, 10)).not.toThrow(); // stepSec 缺省 30
    expect(() => nextPasses(makeElements(), 0, 0, 0, 100, 0, 0)).toThrow(RangeError);
    expect(() => nextPasses(makeElements(), 0, 0, 100, 0)).toThrow(RangeError);
    expect(() => nextPasses(makeElements(), NaN, 0, 0, 100)).toThrow(RangeError);
  });
});

describe('SatelliteOrbit · 过境', () => {
  const tStart = j2000SecFromMs(Date.UTC(2026, 11, 5));
  const eq = makeElements({ semiMajorKm: 7000 });

  it('赤道正下方观测者必有过境：2.2 圈内 ≥ 2 趟，最大仰角 ≈ 90°', () => {
    const passes = nextPasses(eq, 10, 0, tStart, tStart + 2.2 * orbitalPeriodSec(7000), 10, 10);
    expect(passes.length).toBeGreaterThanOrEqual(2);
    for (const p of passes) {
      expect(p.maxElevDeg).toBeGreaterThan(85);
      expect(p.maxElevDeg).toBeLessThanOrEqual(90);
      expect(p.endSec).toBeGreaterThan(p.startSec);
      expect(p.durationSec).toBe(p.endSec - p.startSec);
      expect(p.durationSec).toBeGreaterThan(60);
      expect(p.aosAzDeg).toBeGreaterThanOrEqual(0);
      expect(p.aosAzDeg).toBeLessThan(360);
      expect(p.losAzDeg).toBeGreaterThanOrEqual(0);
      expect(p.losAzDeg).toBeLessThan(360);
      expect(p.maxElevSec).toBeGreaterThanOrEqual(p.startSec);
      expect(p.maxElevSec).toBeLessThanOrEqual(p.endSec);
    }
    // 时间轴单调不重叠
    for (let i = 1; i < passes.length; i++) expect(passes[i].startSec).toBeGreaterThan(passes[i - 1].endSec);
    const fine = nextPasses(eq, 10, 0, tStart, tStart + 2.2 * orbitalPeriodSec(7000), 10, 1);
    for (const p of fine) expect(p.maxElevDeg).toBeGreaterThan(89.5);
  });

  it('过境时长与几何一致：2ψ / (ω_sat − ω_earth)，ψ 由 tan(el) = (cosψ − Re/r)/sinψ 解出', () => {
    const r = 7000;
    const el = 10 * DEG;
    let lo = 0.01;
    let hi = Math.acos(EARTH_RADIUS_KM / r);
    for (let i = 0; i < 100; i++) {
      const mid = 0.5 * (lo + hi);
      if ((Math.cos(mid) - EARTH_RADIUS_KM / r) / Math.sin(mid) < Math.tan(el)) hi = mid;
      else lo = mid;
    }
    const psi = 0.5 * (lo + hi);
    const expectSec = (2 * psi) / (2 * Math.PI / orbitalPeriodSec(r) - (2 * Math.PI) / 86164.0905);
    const p = nextPasses(eq, 10, 0, tStart, tStart + orbitalPeriodSec(r), 10, 10)[0];
    expect(Math.abs(p.durationSec - expectSec)).toBeLessThan(8);
  });

  it('窗口边界：起点已可见 → 起点 = 窗口起点；终点仍可见 → 终点 = 窗口终点；看不到 → 空', () => {
    const p0 = nextPasses(eq, 10, 0, tStart, tStart + orbitalPeriodSec(7000), 10, 10)[0];
    const mid = (p0.startSec + p0.endSec) / 2;
    const partialStart = nextPasses(eq, 10, 0, mid, p0.endSec + 100, 10, 10);
    expect(partialStart).toHaveLength(1);
    expect(partialStart[0].startSec).toBe(mid);
    const partialEnd = nextPasses(eq, 10, 0, p0.startSec - 30, mid, 10, 10);
    expect(partialEnd).toHaveLength(1);
    expect(partialEnd[0].endSec).toBe(mid);
    expect(nextPasses(eq, 10, 0, p0.endSec + 5, p0.endSec + 600, 89, 10)).toHaveLength(0);
    // 赤道轨道对纬度 40° 观测者永远看不到
    expect(nextPasses(eq, 10, 40, tStart, tStart + 3 * orbitalPeriodSec(7000), 0, 30)).toHaveLength(0);
  });

  it('ISS（真实 TLE + J2）对武汉 114.3, 30.5：24 h 过境 2–8 趟，中点仰角 ≥ 门槛', () => {
    const iss = tleToElements(ISS_L1, ISS_L2);
    const passes = nextPasses(iss, 114.3, 30.5, iss.epochJ2000Sec, iss.epochJ2000Sec + 86400, 10, 30, { j2: true });
    expect(passes.length).toBeGreaterThanOrEqual(2);
    expect(passes.length).toBeLessThanOrEqual(8);
    for (let i = 1; i < passes.length; i++) expect(passes[i].startSec).toBeGreaterThan(passes[i - 1].endSec);
    const p = passes[Math.floor(passes.length / 2)];
    const s = sampleSatellite(iss, (p.startSec + p.endSec) / 2, { j2: true });
    const la = lookAngles(s.posEcefKm, 114.3, 30.5, 0);
    expect(la.elevDeg).toBeGreaterThanOrEqual(10);
    expect(la.azDeg).toBeGreaterThanOrEqual(0);
    expect(la.azDeg).toBeLessThan(360);
    for (const q of passes) {
      expect(q.maxElevDeg).toBeGreaterThanOrEqual(10);
      expect(q.durationSec).toBeGreaterThan(60);
      expect(q.durationSec).toBeLessThan(900);
    }
  });

  it('lookAngles：正上方 90°、正东 90°、正北 0°，弦切角 = 半圆心角', () => {
    const zenith = lookAngles(ecefKmFromLonLatHeight(10, 0, 700), 10, 0, 0);
    expect(zenith.elevDeg).toBeCloseTo(90, 9);
    expect(zenith.rangeKm).toBeCloseTo(700, 9);
    const east = lookAngles(ecefKmFromLonLatHeight(10.9, 0, 0), 10, 0, 0);
    expect(east.elevDeg).toBeCloseTo(-0.45, 2);
    expect(Math.abs(east.azDeg - 90)).toBeLessThan(0.5);
    const north = lookAngles(ecefKmFromLonLatHeight(10, 0.9, 0), 10, 0, 0);
    expect(Math.min(north.azDeg, 360 - north.azDeg)).toBeLessThan(0.5);
    expect(north.azDeg).toBeGreaterThanOrEqual(0);
    expect(north.azDeg).toBeLessThan(360);
    // 观测者海拔抬高 → 仰角变化连续
    const h0 = lookAngles(ecefKmFromLonLatHeight(11, 0, 1000), 10, 0, 0);
    const h1 = lookAngles(ecefKmFromLonLatHeight(11, 0, 1000), 10, 0, 1);
    expect(h0.elevDeg).toBeGreaterThan(h1.elevDeg);
  });
});
