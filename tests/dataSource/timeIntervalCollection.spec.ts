/**
 * timeIntervalCollection.spec.ts – W3 时间库（T4）：`TimeInterval` 与
 * `TimeIntervalCollection`。
 *
 * 六属性：
 *  1. 状态：区间按 start 排序保存；`length` / `isEmpty()` / `intervals` 一致。
 *  2. 转移：addInterval / removeInterval / removeAll 触发 `changed`；
 *     findIntervalContainingDate / findDataForTime 返回正确区间与 data。
 *  3. 前置条件：缺 start/stop、非 JulianDate、坏 ISO 串、重叠区间 → 抛错。
 *  4. 后置条件：**阶跃在区间端点的开闭** —— 缺省左闭右开 `[start, stop)`；
 *     isStopIncluded 时闭右；isStartIncluded=false 时开左；相邻区间在共享端点不重叠
 *     （`[0,10)` + `[10,20)` 合法），闭右 + 左闭相接则判重叠。
 *  5. 不变量：不重叠区间集合内任意时刻至多命中一个区间；空区间（start ≥ stop）不含任何时刻。
 *  6. 活性：随机时刻（含端点）反复查询 1000 次，contains 与 (start ≤ t < stop / 端点开闭)
 *     定义逐次一致。
 */
import { describe, expect, it } from 'vitest';
import { TimeInterval } from '../../src/dataSource/TimeInterval';
import { TimeIntervalCollection } from '../../src/dataSource/TimeIntervalCollection';
import { JulianDate } from '../../src/math/JulianDate';

const iso = (s: string): JulianDate => JulianDate.fromIso8601(s);
const t = (seconds: number): JulianDate => iso('2026-01-01T00:00:00Z').addSeconds(seconds);

describe('TimeInterval：端点开闭（左闭右开缺省）', () => {
  it('缺省 [start, stop)：start 含、stop 不含', () => {
    const iv = new TimeInterval({ start: t(0), stop: t(10) });
    expect(iv.isStartIncluded).toBe(true);
    expect(iv.isStopIncluded).toBe(false);
    expect(iv.contains(t(-1))).toBe(false);
    expect(iv.contains(t(0))).toBe(true);
    expect(iv.contains(t(5))).toBe(true);
    expect(iv.contains(t(10))).toBe(false);
    expect(iv.contains(t(11))).toBe(false);
  });

  it('isStopIncluded: true → 闭右；isStartIncluded: false → 开左', () => {
    const closed = new TimeInterval({ start: t(0), stop: t(10), isStopIncluded: true });
    expect(closed.contains(t(10))).toBe(true);
    expect(closed.contains(t(10.0001))).toBe(false);

    const openStart = new TimeInterval({ start: t(0), stop: t(10), isStartIncluded: false });
    expect(openStart.contains(t(0))).toBe(false);
    expect(openStart.contains(t(0.0001))).toBe(true);

    const openBoth = new TimeInterval({
      start: t(0),
      stop: t(10),
      isStartIncluded: false,
      isStopIncluded: false,
    });
    expect(openBoth.contains(t(0))).toBe(false);
    expect(openBoth.contains(t(10))).toBe(false);
    expect(openBoth.contains(t(5))).toBe(true);
  });

  it('空区间：start > stop，或 start === stop 且任一端不含 → 不含任何时刻', () => {
    const inverted = new TimeInterval({ start: t(10), stop: t(0) });
    expect(inverted.isEmpty).toBe(true);
    expect(inverted.contains(t(5))).toBe(false);

    const pointOpen = new TimeInterval({ start: t(5), stop: t(5) });
    expect(pointOpen.isEmpty).toBe(true);
    expect(pointOpen.contains(t(5))).toBe(false);

    const pointClosed = new TimeInterval({
      start: t(5),
      stop: t(5),
      isStartIncluded: true,
      isStopIncluded: true,
    });
    expect(pointClosed.isEmpty).toBe(false);
    expect(pointClosed.contains(t(5))).toBe(true);
    expect(pointClosed.contains(t(5.001))).toBe(false);
  });

  it('fromIso8601：解析 "<start>/<stop>"，坏串 / 缺边界 / 非串 → 抛错', () => {
    const iv = TimeInterval.fromIso8601('2026-01-01T00:00:00Z/2026-01-02T00:00:00Z', 'payload');
    expect(iv.start.toIso8601()).toBe('2026-01-01T00:00:00.000Z');
    expect(iv.stop.toIso8601()).toBe('2026-01-02T00:00:00.000Z');
    expect(iv.data).toBe('payload');
    expect(iv.contains(iso('2026-01-01T12:00:00Z'))).toBe(true);
    expect(iv.contains(iso('2026-01-02T00:00:00Z'))).toBe(false);

    expect(() => TimeInterval.fromIso8601('2026-01-01T00:00:00Z')).toThrow(/<start>\/<stop>/);
    expect(() => TimeInterval.fromIso8601('/2026-01-02T00:00:00Z')).toThrow(/<start>\/<stop>/);
    expect(() => TimeInterval.fromIso8601('2026-01-01T00:00:00Z/')).toThrow(/<start>\/<stop>/);
    expect(() => TimeInterval.fromIso8601('a/b/c')).toThrow(/<start>\/<stop>/);
    expect(() => TimeInterval.fromIso8601('nope/later')).toThrow(/invalid ISO 8601/);
    expect(() => TimeInterval.fromIso8601(123 as unknown as string)).toThrow(/expected a string/);
  });

  it('前置条件：缺 start / stop 或类型不对 → 抛错；构造时防御性拷贝端点', () => {
    expect(() => new TimeInterval({} as never)).toThrow(/start and stop/);
    expect(() => new TimeInterval({ start: t(0), stop: 10 as unknown as JulianDate })).toThrow(/JulianDate/);
    const start = t(0);
    const iv = new TimeInterval({ start, stop: t(10) });
    expect(iv.start).not.toBe(start);
    expect(iv.start.equals(start)).toBe(true);
    expect(() => iv.contains(0 as unknown as JulianDate)).toThrow(/JulianDate/);
  });

  it('equals / clone：边界、开闭标志与 data 全部相同才相等；clone 独立', () => {
    const a = TimeInterval.fromIso8601('2026-01-01T00:00:00Z/2026-01-02T00:00:00Z', 'x');
    const b = a.clone();
    expect(a.equals(b)).toBe(true);
    expect(b).not.toBe(a);
    expect(b.data).toBe('x');
    const c = new TimeInterval({ start: a.start, stop: a.stop, data: 'y' });
    expect(a.equals(c)).toBe(false);
    const d = new TimeInterval({ start: a.start, stop: a.stop, isStopIncluded: true, data: 'x' });
    expect(a.equals(d)).toBe(false);
    expect(a.equals(undefined)).toBe(false);
  });
});

describe('TimeIntervalCollection：排序、查找与变更事件', () => {
  it('乱序加入按 start 排序；length / isEmpty 同步；changed 每次变更触发', () => {
    const col = new TimeIntervalCollection<string>();
    let raised = 0;
    col.changed.addListener(() => raised++);
    expect(col.isEmpty()).toBe(true);
    expect(col.length).toBe(0);

    col.addInterval(TimeInterval.fromIso8601('2026-01-03T00:00:00Z/2026-01-04T00:00:00Z', 'c'));
    col.addInterval(TimeInterval.fromIso8601('2026-01-01T00:00:00Z/2026-01-02T00:00:00Z', 'a'));
    col.addInterval(TimeInterval.fromIso8601('2026-01-02T00:00:00Z/2026-01-03T00:00:00Z', 'b'));
    expect(col.length).toBe(3);
    expect(col.isEmpty()).toBe(false);
    expect(raised).toBe(3);
    expect(col.intervals.map((iv) => iv.data)).toEqual(['a', 'b', 'c']);

    expect(col.contains(iso('2026-01-02T12:00:00Z'))).toBe(true);
    expect(col.findIntervalContainingDate(iso('2026-01-02T12:00:00Z'))?.data).toBe('b');
    expect(col.findDataForTime(iso('2026-01-01T00:00:00Z'))).toBe('a'); // 左闭
    expect(col.findDataForTime(iso('2026-01-04T00:00:00Z'))).toBeUndefined(); // 右开
    expect(col.contains(iso('2025-12-31T23:59:59Z'))).toBe(false);
    expect(col.findIntervalContainingDate(iso('2027-01-01T00:00:00Z'))).toBeUndefined();
  });

  it('相邻区间在共享端点不重叠：[0,10) 与 [10,20) 合法', () => {
    const col = new TimeIntervalCollection<number>();
    col.addInterval(new TimeInterval({ start: t(0), stop: t(10), data: 1 }));
    col.addInterval(new TimeInterval({ start: t(10), stop: t(20), data: 2 }));
    expect(col.length).toBe(2);
    expect(col.findDataForTime(t(9.999))).toBe(1);
    expect(col.findDataForTime(t(10))).toBe(2);
    expect(col.findDataForTime(t(10) .addSeconds(-1e-9))).toBe(1);
    expect(col.contains(t(20))).toBe(false);
  });

  it('前置条件：重叠区间抛错（真重叠 / 闭右相接 / 包含 / 相同区间），报错带两端时间', () => {
    const col = new TimeIntervalCollection<number>();
    col.addInterval(new TimeInterval({ start: t(0), stop: t(10), data: 1 }));
    expect(() => col.addInterval(new TimeInterval({ start: t(5), stop: t(15) }))).toThrow(/overlaps/);
    expect(() => col.addInterval(new TimeInterval({ start: t(-5), stop: t(5) }))).toThrow(/overlaps/);
    expect(() => col.addInterval(new TimeInterval({ start: t(2), stop: t(3) }))).toThrow(/overlaps/);
    expect(() => col.addInterval(new TimeInterval({ start: t(0), stop: t(10) }))).toThrow(/overlaps/);
    // 闭右端点与下一区间左端点相接 → 在 t=10 两侧都含 → 判重
    const closed = new TimeIntervalCollection<number>();
    closed.addInterval(new TimeInterval({ start: t(0), stop: t(10), isStopIncluded: true, data: 1 }));
    expect(() => closed.addInterval(new TimeInterval({ start: t(10), stop: t(20) }))).toThrow(/overlaps/);
    // 报错带服务端时间文本
    try {
      col.addInterval(new TimeInterval({ start: t(5), stop: t(15) }));
      expect.unreachable('overlapping addInterval should throw');
    } catch (error) {
      expect(String(error)).toContain('2026-01-01T00:00:10.000Z');
    }
    expect(() => col.addInterval({ start: t(30), stop: t(40) } as never)).toThrow(/expected a TimeInterval/);
  });

  it('极端哨兵时间（toDate 为 Invalid Date）的重叠报错文案回退安全格式，不抛 RangeError', () => {
    const col = new TimeIntervalCollection();
    const huge = new JulianDate(1e9, 0); // 远超 JS Date 范围 → toISOString 会抛 RangeError
    col.addInterval(new TimeInterval({ start: huge, stop: huge.addSeconds(10) }));
    expect(() => col.addInterval(new TimeInterval({ start: huge, stop: huge.addSeconds(5) }))).toThrow(
      /overlaps \[JD\(1000000000, /
    );
  });

  it('空区间不参与重叠判定（可任意加入）且不影响 contains', () => {
    const col = new TimeIntervalCollection<number>();
    col.addInterval(new TimeInterval({ start: t(5), stop: t(5), data: 1 })); // 空（右开）
    col.addInterval(new TimeInterval({ start: t(0), stop: t(10), data: 2 }));
    col.addInterval(new TimeInterval({ start: t(10), stop: t(0), data: 3 })); // 倒置空
    expect(col.length).toBe(3);
    expect(col.findDataForTime(t(5))).toBe(2);
    expect(col.findDataForTime(t(12))).toBeUndefined();
  });

  it('removeInterval：按身份或按相等移除；removeAll；未命中返回 false 且不触发 changed', () => {
    const col = new TimeIntervalCollection<number>();
    let raised = 0;
    col.changed.addListener(() => raised++);
    const a = col.addInterval(new TimeInterval({ start: t(0), stop: t(10), data: 1 }));
    col.addInterval(new TimeInterval({ start: t(10), stop: t(20), data: 2 }));
    expect(raised).toBe(2);

    expect(col.removeInterval(a)).toBe(true);
    expect(col.length).toBe(1);
    expect(raised).toBe(3);

    // 等值（不同实例）也可移除
    const equivalent = new TimeInterval({ start: t(10), stop: t(20), data: 2 });
    expect(col.removeInterval(equivalent)).toBe(true);
    expect(col.isEmpty()).toBe(true);
    expect(raised).toBe(4);

    expect(col.removeInterval(equivalent)).toBe(false);
    col.removeAll(); // 空集合 no-op
    expect(raised).toBe(4);

    col.addInterval(new TimeInterval({ start: t(0), stop: t(5), data: 3 }));
    col.removeAll();
    expect(col.isEmpty()).toBe(true);
    expect(raised).toBe(6);
  });

  it('clone：深拷贝区间、互不影响', () => {
    const col = new TimeIntervalCollection<number>();
    col.addInterval(new TimeInterval({ start: t(0), stop: t(10), data: 1 }));
    const copy = col.clone();
    expect(copy.length).toBe(1);
    expect(copy.findDataForTime(t(5))).toBe(1);
    copy.removeAll();
    expect(col.length).toBe(1);
    const first = copy.clone();
    first.addInterval(new TimeInterval({ start: t(20), stop: t(30), data: 2 }));
    expect(copy.isEmpty()).toBe(true);
    expect(first.length).toBe(1);
  });

  it('活性：1000 次查询（含端点与区间外）与逐区间线性扫描的定义一致', () => {
    const col = new TimeIntervalCollection<number>();
    const ivs = [
      new TimeInterval({ start: t(0), stop: t(10), data: 0 }),
      new TimeInterval({ start: t(10), stop: t(25), data: 1 }),
      new TimeInterval({ start: t(25), stop: t(25.5), isStopIncluded: true, data: 2 }),
      new TimeInterval({ start: t(30), stop: t(40), isStartIncluded: false, data: 3 }),
    ];
    for (const iv of ivs) col.addInterval(iv);
    for (let k = 0; k < 1000; k++) {
      const query = t((k / 1000) * 45);
      const hits = ivs.filter((iv) => iv.contains(query));
      expect(hits.length).toBeLessThanOrEqual(1); // 不变量：不重叠 → 至多命中一个
      expect(col.contains(query)).toBe(hits.length === 1);
      expect(col.findDataForTime(query)).toBe(hits[0]?.data);
    }
    // 端点定点核对
    expect(col.findDataForTime(t(0))).toBe(0);
    expect(col.findDataForTime(t(10))).toBe(1);
    expect(col.findDataForTime(t(25))).toBe(2);
    expect(col.findDataForTime(t(25.5))).toBe(2); // 闭右
    expect(col.findDataForTime(t(30))).toBeUndefined(); // 开左
    expect(col.findDataForTime(t(30.001))).toBe(3);
  });
});
