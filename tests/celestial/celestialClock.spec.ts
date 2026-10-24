import { describe, it, expect } from 'vitest';
import {
  sunDirectionECEF,
  moonDirectionECEF,
  elevationDeg,
  daylightFactor,
  smoothstep,
  normalizeLocalDate,
  formatDayLabel,
  formatTimeLabel,
  julianDay,
} from '../../src/celestial/CelestialClock';

/**
 * 星历模块闸门测试（昼夜循环 96 页）。
 *
 * 校准锚点为参考项目（threejswaterpro 复刻）验证文档公开值：
 * 东京（35.7455N, 139.8146E）夏至正午太阳仰角 ≈77.69°、冬至正午 ≈30.81°。
 * 自写低精度算法（天文年历/Meeus 截断）目标误差 <0.5°。
 */
const TOKYO_LAT = 35.7455;
const TOKYO_LON = 139.8146;

/** 归一化 ECEF 向量的模长偏差。 */
function lengthErr(v: readonly number[]): number {
  return Math.abs(Math.hypot(v[0], v[1], v[2]) - 1);
}

/** 观测点 ENU 局部坐标（东/北/上分量），用于方位角断言。 */
function enuComponents(
  v: readonly [number, number, number], latDeg: number, lonDeg: number,
): { east: number; north: number; up: number } {
  const d = Math.PI / 180;
  const phi = latDeg * d, lam = lonDeg * d;
  const east = -Math.sin(lam) * v[0] + Math.cos(lam) * v[1];
  const north = -Math.sin(phi) * Math.cos(lam) * v[0]
    - Math.sin(phi) * Math.sin(lam) * v[1] + Math.cos(phi) * v[2];
  const up = Math.cos(phi) * Math.cos(lam) * v[0]
    + Math.cos(phi) * Math.sin(lam) * v[1] + Math.sin(phi) * v[2];
  return { east, north, up };
}

describe('太阳星历：东京校准锚点（<0.5° 硬指标）', () => {
  it('夏至 dayOfYear=172 正午仰角 ≈77.69°', () => {
    const sun = sunDirectionECEF(172, 12.0, TOKYO_LAT, TOKYO_LON);
    expect(lengthErr(sun)).toBeLessThan(1e-6);
    expect(elevationDeg(sun, TOKYO_LAT, TOKYO_LON)).toBeCloseTo(77.69, 1);
  });

  it('冬至 dayOfYear=355 正午仰角 ≈30.81°', () => {
    const sun = sunDirectionECEF(355, 12.0, TOKYO_LAT, TOKYO_LON);
    expect(lengthErr(sun)).toBeLessThan(1e-6);
    expect(elevationDeg(sun, TOKYO_LAT, TOKYO_LON)).toBeCloseTo(30.81, 1);
  });

  it('正午方位角南偏（180°±10°，太阳在中天附近偏南）', () => {
    const sun = sunDirectionECEF(172, 12.0, TOKYO_LAT, TOKYO_LON);
    const { east, north } = enuComponents(sun, TOKYO_LAT, TOKYO_LON);
    const azDeg = Math.atan2(east, north) * 180 / Math.PI;
    expect(azDeg).toBeGreaterThan(170);
    expect(azDeg).toBeLessThan(190);
  });

  it('午夜太阳深在地下（elevation < -20°），且与正午方向夹角 > 90°', () => {
    const noon = sunDirectionECEF(172, 12.0, TOKYO_LAT, TOKYO_LON);
    const mid = sunDirectionECEF(172, 0.0, TOKYO_LAT, TOKYO_LON);
    expect(elevationDeg(mid, TOKYO_LAT, TOKYO_LON)).toBeLessThan(-20);
    const dot = noon[0] * mid[0] + noon[1] * mid[1] + noon[2] * mid[2];
    expect(dot).toBeLessThan(0); // 相差 ~12h → 夹角必超 90°
  });
});

describe('跨日 / 跨年循环边界', () => {
  it('normalizeLocalDate 跨午夜进位 / 年末回绕 / 倒放回正', () => {
    expect(normalizeLocalDate(170, 25)).toEqual({ dayOfYear: 171, timeOfDay: 1 });
    expect(normalizeLocalDate(365, 24)).toEqual({ dayOfYear: 1, timeOfDay: 0 });
    expect(normalizeLocalDate(1, -1)).toEqual({ dayOfYear: 365, timeOfDay: 23 });
    expect(normalizeLocalDate(1, 0)).toEqual({ dayOfYear: 1, timeOfDay: 0 });
  });

  it('全年抽样方向恒为单位长度且有限（越界时刻/倒放含在内）', () => {
    for (let day = 1; day <= 365; day += 37) {
      for (let tod = -48; tod <= 72; tod += 3.7) {
        const sun = sunDirectionECEF(day, tod, 31.15, 121.65);
        expect(sun.every(Number.isFinite)).toBe(true);
        expect(lengthErr(sun)).toBeLessThan(1e-6);
      }
    }
  });

  it('儒略日随 dayOfYear/timeOfDay 线性推进（1 天 = +1，1 小时 = +1/24）', () => {
    expect(julianDay(10, 0, 0)).toBeCloseTo(julianDay(9, 0, 0) + 1, 10);
    expect(julianDay(10, 1, 0)).toBeCloseTo(julianDay(10, 0, 0) + 1 / 24, 10);
  });
});

describe('月亮星历（独立星历，非太阳反方向）', () => {
  it('方向有限且为单位长度（全年抽样）', () => {
    for (let day = 1; day <= 365; day += 53) {
      for (let tod = 0; tod < 24; tod += 5) {
        const moon = moonDirectionECEF(day, tod, 31.15, 121.65);
        expect(moon.every(Number.isFinite)).toBe(true);
        expect(lengthErr(moon)).toBeLessThan(1e-6);
        expect(Math.abs(elevationDeg(moon, 31.15, 121.65))).toBeLessThanOrEqual(90);
      }
    }
  });

  it('月亮方向不与太阳方向重合/镜像（独立轨道）', () => {
    const sun = sunDirectionECEF(170, 15, 31.15, 121.65);
    const moon = moonDirectionECEF(170, 15, 31.15, 121.65);
    const dot = sun[0] * moon[0] + sun[1] * moon[1] + sun[2] * moon[2];
    expect(Math.abs(dot)).toBeLessThan(0.999); // 夹角既非 0° 也非 180°
  });

  it('月亮随时间移动（相邻小时方向不同）', () => {
    const a = moonDirectionECEF(170, 0, 31.15, 121.65);
    const b = moonDirectionECEF(170, 6, 31.15, 121.65);
    const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    expect(dot).toBeLessThan(0.9999); // 6h 内月方向必变（~4.5°/h 视转动叠加）
  });
});

describe('daylightFactor 晨昏蒙影', () => {
  it('随太阳升高单调（冬至东京日出上升带 + 全天边界）', () => {
    const f = (tod: number): number =>
      daylightFactor(sunDirectionECEF(355, tod, TOKYO_LAT, TOKYO_LON), TOKYO_LAT, TOKYO_LON);
    expect(f(0)).toBe(0);        // 冬至午夜：太阳深地下
    expect(f(6.5)).toBeLessThan(f(7.2));
    expect(f(7.2)).toBeLessThan(f(8));
    expect(f(8)).toBeLessThanOrEqual(f(12));
    expect(f(12)).toBeGreaterThan(f(17));
    expect(f(17)).toBeGreaterThanOrEqual(f(17.8));
    expect(f(23)).toBe(0);
  });

  it('正午全昼为 1、地下全夜为 0，且 smoothstep 边界正确', () => {
    const noon = sunDirectionECEF(172, 12.0, TOKYO_LAT, TOKYO_LON);
    expect(daylightFactor(noon, TOKYO_LAT, TOKYO_LON)).toBe(1);
    expect(smoothstep(-6, 8, -10)).toBe(0);
    expect(smoothstep(-6, 8, 10)).toBe(1);
    expect(smoothstep(-6, 8, 1)).toBeGreaterThan(0.4);
    expect(smoothstep(-6, 8, 1)).toBeLessThan(0.6);
  });
});

describe('UI 标签纯函数', () => {
  it('formatDayLabel 输出 MM/DD（2026 非闰年）', () => {
    expect(formatDayLabel(1)).toBe('01/01');
    expect(formatDayLabel(172)).toBe('06/21'); // 夏至
    expect(formatDayLabel(355)).toBe('12/21'); // 冬至
    expect(formatDayLabel(365)).toBe('12/31');
    expect(formatDayLabel(60)).toBe('03/01');  // 平年 3 月 1 日
  });

  it('formatTimeLabel 输出 HH:MM', () => {
    expect(formatTimeLabel(15)).toBe('15:00');
    expect(formatTimeLabel(0.05)).toBe('00:03');
    expect(formatTimeLabel(23.98)).toBe('23:58');
    expect(formatTimeLabel(24)).toBe('00:00');
  });
});
