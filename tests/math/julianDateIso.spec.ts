/**
 * julianDateIso.spec.ts – W3 时间库（T4）：`JulianDate` 的 ISO 8601 双向转换、
 * 比较算子与 `fromDate` / `toDate` 往返。
 *
 * 六属性：
 *  1. 状态：`dayNumber` / `secondsOfDay` 规范化到 [0, 86400)，已知时刻硬编码
 *     （2026-01-01T00:00:00Z → dayNumber 2461041、secondsOfDay 43200；Cesium 同款）。
 *  2. 转移：`addSeconds` 跨午夜进位；`fromIso8601` 的时区偏移换算到 UTC。
 *  3. 前置条件：非法 ISO 串 / 不存在的日历日 / 非法 Date → 抛错（不静默产 NaN）。
 *  4. 后置条件：`fromIso8601(toIso8601())` 逐位相等（含毫秒）；`toDate` 往返。
 *  5. 不变量：compare 反对称（compare(a,b) === −compare(b,a)）；clone 独立。
 *  6. 活性：单调整秒推进 1000 次，比较严格递增、ISO 往返恒等。
 *
 * 回归：旧 `fromDate` 缺 Meeus 月回卷（1/2 月整日偏一天、`toDate` 反解回上一年 12 月 31 日），
 * 本 spec 用 2026-01-01 / 2024-02-29 钉死。
 */
import { describe, expect, it } from 'vitest';
import { JulianDate } from '../../src/math/JulianDate';

describe('JulianDate.fromIso8601 / toIso8601', () => {
  it('状态：已知时刻的 dayNumber / secondsOfDay 硬编码（Cesium 约定）', () => {
    const jd = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
    expect(jd.dayNumber).toBe(2461041);
    expect(jd.secondsOfDay).toBe(43200);

    const noon = JulianDate.fromIso8601('2000-01-01T12:00:00Z');
    expect(noon.dayNumber).toBe(2451545);
    expect(noon.secondsOfDay).toBe(0);
    expect(noon.toJulianDate()).toBe(2451545.0);
  });

  it('后置条件：往返 fromIso8601(toIso8601()) 逐位相等（含毫秒与跨年）', () => {
    const samples = [
      '2026-01-01T00:00:00.000Z',
      '2026-01-01T00:00:00.250Z',
      '2026-02-28T23:59:59.999Z',
      '2024-02-29T12:34:56.789Z', // 闰日
      '2000-01-01T00:00:00.000Z',
      '1999-12-31T23:59:59.000Z',
      '2026-12-31T23:59:59.500Z',
      '2026-06-15T06:30:00.001Z',
    ];
    for (const iso of samples) {
      const jd = JulianDate.fromIso8601(iso);
      expect(jd.toIso8601()).toBe(iso);
      const again = JulianDate.fromIso8601(jd.toIso8601());
      expect(again.dayNumber).toBe(jd.dayNumber);
      expect(again.secondsOfDay).toBe(jd.secondsOfDay);
      expect(again.equals(jd)).toBe(true);
    }
  });

  it('转移：无时区按 UTC；±hh:mm / ±hhmm 偏移换算到 UTC；仅日期 = 当日零点', () => {
    const midnight = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
    expect(JulianDate.fromIso8601('2026-01-01T00:00:00').equals(midnight)).toBe(true);
    expect(JulianDate.fromIso8601('2026-01-01').equals(midnight)).toBe(true);
    expect(JulianDate.fromIso8601('2026-01-01T08:00:00+08:00').equals(midnight)).toBe(true);
    expect(JulianDate.fromIso8601('2026-01-01T08:00:00+0800').equals(midnight)).toBe(true);
    expect(JulianDate.fromIso8601('2025-12-31T19:00:00-05:00').equals(midnight)).toBe(true);
    expect(JulianDate.fromIso8601('2026-01-01T14:00:00+14:00').equals(midnight)).toBe(true);
    expect(JulianDate.fromIso8601('2026-01-01 00:00:00Z').equals(midnight)).toBe(true);
    // 小数点后任意位保留到毫秒
    expect(JulianDate.fromIso8601('2026-01-01T00:00:00.25Z').secondsOfDay).toBeCloseTo(43200.25, 9);
    expect(JulianDate.fromIso8601('2026-01-01T00:00:00.1234Z').toIso8601()).toBe('2026-01-01T00:00:00.123Z');
  });

  it('前置条件：非法串 / 不存在的日期 / 非法偏移 → 抛错', () => {
    expect(() => JulianDate.fromIso8601('')).toThrow(/invalid ISO 8601/);
    expect(() => JulianDate.fromIso8601('not a date')).toThrow(/invalid ISO 8601/);
    expect(() => JulianDate.fromIso8601('2026-1-1')).toThrow(/invalid ISO 8601/);
    expect(() => JulianDate.fromIso8601('2026-01-01T25:00:00Z')).toThrow(/invalid calendar date/);
    expect(() => JulianDate.fromIso8601('2026-01-01T00:60:00Z')).toThrow(/invalid calendar date/);
    expect(() => JulianDate.fromIso8601('2026-02-30T00:00:00Z')).toThrow(/invalid calendar date/);
    expect(() => JulianDate.fromIso8601('2026-13-01T00:00:00Z')).toThrow(/invalid calendar date/);
    expect(() => JulianDate.fromIso8601('2026-01-01T00:00:00+25:00')).toThrow(/invalid UTC offset/);
    expect(() => JulianDate.fromIso8601(42 as unknown as string)).toThrow(/expected a string/);
  });

  it('不变量：compare / lessThan / lessThanOrEquals / greaterThan / greaterThanOrEquals', () => {
    const a = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
    const b = a.addSeconds(1);
    const c = JulianDate.fromIso8601('2025-12-31T23:59:59.999Z');
    expect(JulianDate.compare(a, b)).toBe(-1);
    expect(JulianDate.compare(b, a)).toBe(1);
    expect(JulianDate.compare(a, a.clone())).toBe(0);
    expect(JulianDate.lessThan(c, a)).toBe(true);
    expect(JulianDate.lessThan(a, a)).toBe(false);
    expect(JulianDate.lessThanOrEquals(a, a)).toBe(true);
    expect(JulianDate.greaterThan(b, a)).toBe(true);
    expect(JulianDate.greaterThanOrEquals(a, a)).toBe(true);
    expect(JulianDate.greaterThanOrEquals(c, a)).toBe(false);
    // 反对称（不变量）
    for (const [x, y] of [[a, b], [b, c], [c, a]] as const) {
      expect(Math.sign(JulianDate.compare(x, y))).toBe(-Math.sign(JulianDate.compare(y, x)));
    }
  });

  it('clone 独立：改动副本（addSeconds）不影响原对象', () => {
    const a = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
    const b = a.clone();
    expect(b.equals(a)).toBe(true);
    expect(b).not.toBe(a);
    const moved = b.addSeconds(3600);
    expect(moved.secondsOfDay).toBe(43200 + 3600);
    expect(a.secondsOfDay).toBe(43200);
  });

  it('活性：单调推进 1000 次 addSeconds(1)，严格递增且 ISO 往返恒等', () => {
    let t = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
    const start = t;
    for (let i = 1; i <= 1000; i++) {
      const next = t.addSeconds(1);
      expect(JulianDate.greaterThan(next, t)).toBe(true);
      expect(next.secondsDifference(t)).toBeCloseTo(1, 9);
      expect(JulianDate.fromIso8601(next.toIso8601()).secondsDifference(next)).toBe(0);
      t = next;
    }
    expect(t.secondsDifference(start)).toBeCloseTo(1000, 9);
  });
});

describe('JulianDate.fromDate / toDate', () => {
  it('回归：1 月 / 2 月 / 闰日往返原样（旧 Meeus 实现缺月回卷，1 月会偏一整天）', () => {
    const cases = [
      Date.UTC(2026, 0, 1),          // 2026-01-01
      Date.UTC(2026, 1, 1),          // 2026-02-01
      Date.UTC(2026, 1, 28, 23, 59, 59),
      Date.UTC(2024, 1, 29, 12, 0, 0), // 闰日
      Date.UTC(2000, 0, 1),
      Date.UTC(2026, 11, 31, 23, 59, 59, 999),
    ];
    for (const ms of cases) {
      const date = new Date(ms);
      const jd = JulianDate.fromDate(date);
      expect(jd.toDate().getTime()).toBe(ms);
      expect(jd.toIso8601()).toBe(date.toISOString());
    }
    const jan1 = JulianDate.fromDate(new Date(Date.UTC(2026, 0, 1)));
    expect(jan1.dayNumber).toBe(2461041);
    expect(jan1.secondsOfDay).toBe(43200);
  });

  it('与 fromIso8601 一致：fromDate(d) 等于 fromIso8601(d.toISOString())', () => {
    const date = new Date(Date.UTC(2026, 0, 15, 8, 30, 15, 500));
    const fromDate = JulianDate.fromDate(date);
    const fromIso = JulianDate.fromIso8601(date.toISOString());
    expect(fromDate.dayNumber).toBe(fromIso.dayNumber);
    expect(fromDate.secondsOfDay).toBe(fromIso.secondsOfDay);
  });

  it('前置条件：无效 Date 抛错；now() 返回有限值', () => {
    expect(() => JulianDate.fromDate(new Date('not a date'))).toThrow(/invalid Date/);
    const now = JulianDate.now();
    expect(Number.isFinite(now.dayNumber)).toBe(true);
    expect(now.secondsOfDay).toBeGreaterThanOrEqual(0);
    expect(now.secondsOfDay).toBeLessThan(86400);
  });
});
