import { JulianDate } from '../math/JulianDate';

/**
 * Constructor options for {@link TimeInterval}.
 * @typeParam T - Type of the user data carried by the interval.
 */
export interface TimeIntervalOptions<T = unknown> {
  /** Interval start time. */
  start: JulianDate;
  /** Interval stop time. */
  stop: JulianDate;
  /** Whether `start` itself is inside the interval. Default `true` (left-closed). */
  isStartIncluded?: boolean;
  /** Whether `stop` itself is inside the interval. Default `false` (right-open). */
  isStopIncluded?: boolean;
  /** Arbitrary payload associated with the interval (sampled values, labels, ...). */
  data?: T;
}

/**
 * TimeInterval - A half-open (left-closed / right-open by default) time
 * interval `[start, stop)` with arbitrary `data`, mirroring Cesium's
 * `TimeInterval`.
 *
 * ```typescript
 * const iv = TimeInterval.fromIso8601('2026-01-01T00:00:00Z/2026-01-02T00:00:00Z');
 * iv.contains(JulianDate.fromIso8601('2026-01-01T00:00:00Z')); // true
 * iv.contains(iv.stop);                                        // false (right-open)
 * ```
 */
export class TimeInterval<T = unknown> {
  /** Interval start (defensive copy of the constructor argument). */
  readonly start: JulianDate;
  /** Interval stop (defensive copy of the constructor argument). */
  readonly stop: JulianDate;
  /** Whether `start` belongs to the interval. */
  readonly isStartIncluded: boolean;
  /** Whether `stop` belongs to the interval. */
  readonly isStopIncluded: boolean;
  /** Payload attached to the interval. */
  data: T | undefined;

  constructor(options: TimeIntervalOptions<T>) {
    if (!options || !(options.start instanceof JulianDate) || !(options.stop instanceof JulianDate)) {
      throw new Error('TimeInterval: start and stop must be JulianDate instances');
    }
    this.start = options.start.clone();
    this.stop = options.stop.clone();
    this.isStartIncluded = options.isStartIncluded ?? true;
    this.isStopIncluded = options.isStopIncluded ?? false;
    this.data = options.data;
  }

  /**
   * True when the interval contains no time at all: `start > stop`, or
   * `start === stop` and at least one end is excluded.
   */
  get isEmpty(): boolean {
    const order = JulianDate.compare(this.start, this.stop);
    if (order > 0) return true;
    if (order === 0) return !(this.isStartIncluded && this.isStopIncluded);
    return false;
  }

  /**
   * Whether `time` lies inside the interval. Empty intervals contain nothing.
   * End inclusion follows `isStartIncluded` / `isStopIncluded`.
   */
  contains(time: JulianDate): boolean {
    if (!(time instanceof JulianDate)) {
      throw new Error('TimeInterval.contains: time must be a JulianDate');
    }
    if (this.isEmpty) return false;
    const afterStart = this.isStartIncluded
      ? JulianDate.greaterThanOrEquals(time, this.start)
      : JulianDate.greaterThan(time, this.start);
    const beforeStop = this.isStopIncluded
      ? JulianDate.lessThanOrEquals(time, this.stop)
      : JulianDate.lessThan(time, this.stop);
    return afterStart && beforeStop;
  }

  /** True when both intervals have identical bounds, end flags and data. */
  equals(other: TimeInterval<T> | undefined): boolean {
    if (this === other) return true;
    if (!other) return false;
    return (
      this.isStartIncluded === other.isStartIncluded &&
      this.isStopIncluded === other.isStopIncluded &&
      this.data === other.data &&
      JulianDate.compare(this.start, other.start) === 0 &&
      JulianDate.compare(this.stop, other.stop) === 0
    );
  }

  /** Deep copy of the interval (the `data` reference is shared). */
  clone(): TimeInterval<T> {
    return new TimeInterval<T>({
      start: this.start,
      stop: this.stop,
      isStartIncluded: this.isStartIncluded,
      isStopIncluded: this.isStopIncluded,
      ...(this.data !== undefined ? { data: this.data } : {}),
    });
  }

  /**
   * Parse a Cesium-style ISO 8601 interval `"<start>/<stop>"` (each side
   * accepted by {@link JulianDate.fromIso8601}); both bounds are required.
   * The result is left-closed / right-open.
   *
   * @param iso  - e.g. `'2026-01-01T00:00:00Z/2026-01-02T00:00:00Z'`
   * @param data - optional payload stored on the interval
   * @throws when the string is not exactly two valid ISO 8601 dates separated by `/`.
   */
  static fromIso8601<T = unknown>(iso: string, data?: T): TimeInterval<T> {
    if (typeof iso !== 'string') {
      throw new Error('TimeInterval.fromIso8601: expected a string');
    }
    const parts = iso.split('/');
    if (parts.length !== 2 || parts[0].trim() === '' || parts[1].trim() === '') {
      throw new Error(`TimeInterval.fromIso8601: expected "<start>/<stop>", got "${iso}"`);
    }
    return new TimeInterval<T>({
      start: JulianDate.fromIso8601(parts[0]),
      stop: JulianDate.fromIso8601(parts[1]),
      ...(data !== undefined ? { data } : {}),
    });
  }
}

export default TimeInterval;
