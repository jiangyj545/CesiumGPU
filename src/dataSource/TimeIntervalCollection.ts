import { JulianDate } from '../math/JulianDate';
import { Event } from './Event';
import { TimeInterval } from './TimeInterval';

/**
 * 安全的 ISO 8601 格式化：极端哨兵时间（`toDate()` 为 Invalid Date）时
 * 回退到 `dayNumber/secondsOfDay`，避免错误文案本身抛 RangeError。
 */
function formatTime(time: JulianDate): string {
  try {
    return time.toIso8601();
  } catch {
    return `JD(${time.dayNumber}, ${time.secondsOfDay})`;
  }
}

/**
 * True when two non-empty intervals share at least one instant (touching at a
 * boundary counts only when both ends include it).
 */
function intervalsOverlap<T>(a: TimeInterval<T>, b: TimeInterval<T>): boolean {
  if (a.isEmpty || b.isEmpty) return false;
  const first = JulianDate.lessThanOrEquals(a.start, b.start) ? a : b;
  const second = first === a ? b : a;
  const order = JulianDate.compare(first.stop, second.start);
  if (order > 0) return true; // first ends after second starts
  if (order < 0) return false; // gap between them
  // Touching at a single instant: only an overlap when both sides include it.
  return first.isStopIncluded && second.isStartIncluded;
}

/**
 * TimeIntervalCollection - An ordered set of non-overlapping
 * {@link TimeInterval}s with data lookup, mirroring Cesium's
 * `TimeIntervalCollection` (subset).
 *
 * Intervals are kept sorted by `start`; adding an interval that overlaps an
 * existing non-empty interval throws. `changed` is raised after every
 * mutation (add / remove / removeAll).
 *
 * ```typescript
 * const availability = new TimeIntervalCollection();
 * availability.addInterval(TimeInterval.fromIso8601('2026-01-01T00:00:00Z/2026-01-02T00:00:00Z'));
 * entity.availability = availability;
 * ```
 */
export class TimeIntervalCollection<T = unknown> {
  /** Raised with this collection after `addInterval` / `removeInterval` / `removeAll`. */
  readonly changed: Event<[TimeIntervalCollection<T>]> = new Event();

  private _intervals: TimeInterval<T>[] = [];

  /** Number of intervals in the collection. */
  get length(): number {
    return this._intervals.length;
  }

  /** Read-only view of the intervals, sorted by `start`. */
  get intervals(): readonly TimeInterval<T>[] {
    return this._intervals;
  }

  /** True when the collection holds no intervals. */
  isEmpty(): boolean {
    return this._intervals.length === 0;
  }

  /**
   * Add an interval, keeping the collection sorted by `start`.
   *
   * @returns the added interval.
   * @throws when `interval` is not a {@link TimeInterval} or overlaps an
   *   existing non-empty interval.
   */
  addInterval(interval: TimeInterval<T>): TimeInterval<T> {
    if (!(interval instanceof TimeInterval)) {
      throw new Error('TimeIntervalCollection.addInterval: expected a TimeInterval');
    }
    for (const existing of this._intervals) {
      if (intervalsOverlap(existing, interval)) {
        throw new Error(
          `TimeIntervalCollection.addInterval: interval [${formatTime(interval.start)}, ${formatTime(interval.stop)}) ` +
          `overlaps [${formatTime(existing.start)}, ${formatTime(existing.stop)})`
        );
      }
    }
    this._intervals.push(interval);
    this._intervals.sort((a, b) => JulianDate.compare(a.start, b.start));
    this.changed.raiseEvent(this);
    return interval;
  }

  /**
   * Remove an interval (by identity, or by equal bounds / flags / data).
   * @returns true if an interval was removed.
   */
  removeInterval(interval: TimeInterval<T>): boolean {
    const index = this._intervals.findIndex((iv) => iv === interval || iv.equals(interval));
    if (index === -1) return false;
    this._intervals.splice(index, 1);
    this.changed.raiseEvent(this);
    return true;
  }

  /** Remove every interval. Raises `changed` once when anything was removed. */
  removeAll(): void {
    if (this._intervals.length === 0) return;
    this._intervals.length = 0;
    this.changed.raiseEvent(this);
  }

  /** True when any interval contains `time`. */
  contains(time: JulianDate): boolean {
    return this.findIntervalContainingDate(time) !== undefined;
  }

  /** The first interval containing `time`, or undefined. */
  findIntervalContainingDate(time: JulianDate): TimeInterval<T> | undefined {
    for (const interval of this._intervals) {
      if (interval.contains(time)) return interval;
    }
    return undefined;
  }

  /** `data` of the interval containing `time`, or undefined when none does. */
  findDataForTime(time: JulianDate): T | undefined {
    return this.findIntervalContainingDate(time)?.data;
  }

  /** Copy of the collection (intervals are deep-copied; `data` references are shared). */
  clone(): TimeIntervalCollection<T> {
    const copy = new TimeIntervalCollection<T>();
    for (const interval of this._intervals) {
      copy._intervals.push(interval.clone());
    }
    return copy;
  }
}

export default TimeIntervalCollection;
