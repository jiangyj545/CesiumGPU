/**
 * Days from 1970-01-01 to the given proleptic-Gregorian civil date (Howard
 * Hinnant's `days_from_civil`). Exact for every year (no month rollover edge
 * cases like the textbook Meeus formula in January / February).
 */
function daysFromCivil(year: number, month: number, day: number): number {
  const y   = month <= 2 ? year - 1 : year;
  const era = Math.floor(y / 400);
  const yoe = y - era * 400;                                           // [0, 399]
  const doy = Math.floor((153 * (month + (month > 2 ? -3 : 9)) + 2) / 5) + day - 1; // [0, 365]
  const doe = yoe * 365 + Math.floor(yoe / 4) - Math.floor(yoe / 100) + doy; // [0, 146096]
  return era * 146097 + doe - 719468;
}

/** JD 2440587.5 = 1970-01-01T00:00:00Z; midnight of a civil date has dayNumber 2440587 + days. */
const UNIX_EPOCH_DAY_NUMBER = 2440587;

/**
 * JulianDate - A representation of a date and time in the Julian date format,
 * matching Cesium's JulianDate API.
 *
 * Convention (Cesium-compatible): the full Julian date is
 * `dayNumber + secondsOfDay / 86400`, i.e. `dayNumber` is the integer Julian
 * Day Number at **noon UTC** of the calendar day and `secondsOfDay` counts from
 * that noon (midnight = 43200). `2026-01-01T00:00:00Z` therefore is
 * `dayNumber 2461041`, `secondsOfDay 43200`.
 */
export class JulianDate {
  /** Seconds per day. */
  static readonly SECONDS_PER_DAY = 86400;

  /** The Julian day number (integer part of the Julian date). */
  readonly dayNumber: number;
  /** The number of seconds elapsed into the day (0..86400). */
  readonly secondsOfDay: number;

  constructor(dayNumber: number = 0, secondsOfDay: number = 0) {
    // Normalise so secondsOfDay is always in [0, 86400)
    const extraDays = Math.floor(secondsOfDay / 86400);
    this.dayNumber    = dayNumber + extraDays;
    this.secondsOfDay = secondsOfDay - extraDays * 86400;
  }

  /**
   * Create a JulianDate from a JavaScript Date (treated as UTC), keeping
   * milliseconds.
   *
   * @throws when the Date is invalid (`NaN` time value).
   */
  static fromDate(date: Date): JulianDate {
    const time = date.getTime();
    if (!Number.isFinite(time)) {
      throw new Error('JulianDate.fromDate: invalid Date (NaN time value)');
    }
    const secondsOfDay =
      date.getUTCHours() * 3600 +
      date.getUTCMinutes() * 60 +
      date.getUTCSeconds() +
      date.getUTCMilliseconds() / 1000;
    // The constructor folds the +12 h noon offset into dayNumber / secondsOfDay.
    return new JulianDate(
      daysFromCivil(date.getUTCFullYear(), date.getUTCMonth() + 1, date.getUTCDate()) + UNIX_EPOCH_DAY_NUMBER,
      secondsOfDay + 43200
    );
  }

  /**
   * Create a JulianDate from an ISO 8601 string.
   *
   * Accepted forms: `YYYY-MM-DD`, `YYYY-MM-DDThh:mm[:ss[.sss]]`, with `T` or a
   * space separator, optional fractional seconds (any precision, kept to the
   * millisecond) and an optional `Z` / `±hh:mm` / `±hhmm` offset. A missing
   * offset means UTC (Cesium treats a bare wall-clock string as UTC too).
   *
   * @throws when the string is not a supported ISO 8601 date or names a
   *   non-existent calendar day (e.g. `2026-02-30`).
   */
  static fromIso8601(iso: string): JulianDate {
    if (typeof iso !== 'string') {
      throw new Error('JulianDate.fromIso8601: expected a string');
    }
    const text = iso.trim();
    const match = /^(\d{4})-(\d{2})-(\d{2})(?:[Tt ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?)?(Z|z|[+-]\d{2}:?\d{2})?$/.exec(text);
    if (!match) {
      throw new Error(`JulianDate.fromIso8601: invalid ISO 8601 date "${iso}"`);
    }
    const year   = Number(match[1]);
    const month  = Number(match[2]);
    const day    = Number(match[3]);
    const hour   = match[4] === undefined ? 0 : Number(match[4]);
    const minute = match[5] === undefined ? 0 : Number(match[5]);
    const second = match[6] === undefined ? 0 : Number(match[6]);
    const fraction = match[7] === undefined ? 0 : Number(`0.${match[7]}`);
    const zone = match[8];

    const probe = new Date(Date.UTC(year, month - 1, day));
    if (
      probe.getUTCFullYear() !== year ||
      probe.getUTCMonth() !== month - 1 ||
      probe.getUTCDate() !== day ||
      hour > 23 || minute > 59 || second > 60 ||
      !Number.isFinite(fraction)
    ) {
      throw new Error(`JulianDate.fromIso8601: invalid calendar date "${iso}"`);
    }

    let secondsOfDay = hour * 3600 + minute * 60 + second + fraction;
    if (zone !== undefined && zone !== 'Z' && zone !== 'z') {
      const sign = zone[0] === '-' ? -1 : 1;
      const digits = zone.slice(1).replace(':', '');
      const offsetHours = Number(digits.slice(0, 2));
      const offsetMinutes = Number(digits.slice(2, 4));
      if (!Number.isFinite(offsetHours) || !Number.isFinite(offsetMinutes) || offsetHours > 23 || offsetMinutes > 59) {
        throw new Error(`JulianDate.fromIso8601: invalid UTC offset in "${iso}"`);
      }
      // 08:00+08:00 is 00:00Z: subtract the offset to obtain UTC wall time.
      secondsOfDay -= sign * (offsetHours * 3600 + offsetMinutes * 60);
    }

    // The constructor normalises the (possibly negative) offset into day carries.
    return new JulianDate(
      daysFromCivil(year, month, day) + UNIX_EPOCH_DAY_NUMBER,
      secondsOfDay + 43200
    );
  }

  /**
   * Return a JulianDate representing the current UTC time.
   */
  static now(): JulianDate {
    return JulianDate.fromDate(new Date());
  }

  /**
   * Return the full Julian date as a floating-point number.
   * J2000.0 = 2451545.0
   */
  toJulianDate(): number {
    return this.dayNumber + this.secondsOfDay / 86400.0;
  }

  /**
   * Convert back to a JavaScript Date (UTC), rounded to the nearest millisecond.
   * Exact inverse of {@link JulianDate.fromDate} for every millisecond.
   */
  toDate(): Date {
    // JD 2440587.5 = 1970-01-01T00:00:00Z; dayNumber counts from noon.
    const daysSinceUnixEpoch = this.dayNumber - 2440587;
    const unixMs = daysSinceUnixEpoch * 86400000 + Math.round(this.secondsOfDay * 1000) - 43200000;
    return new Date(unixMs);
  }

  /** ISO 8601 representation `YYYY-MM-DDThh:mm:ss.sssZ` (always UTC, millisecond precision). */
  toIso8601(): string {
    return this.toDate().toISOString();
  }

  /** Copy this date. */
  clone(): JulianDate {
    return new JulianDate(this.dayNumber, this.secondsOfDay);
  }

  /**
   * Add the given number of seconds and return a new JulianDate.
   */
  addSeconds(seconds: number): JulianDate {
    return new JulianDate(this.dayNumber, this.secondsOfDay + seconds);
  }

  /**
   * Difference in seconds: this - other.
   */
  secondsDifference(other: JulianDate): number {
    return (this.dayNumber - other.dayNumber) * 86400
         + (this.secondsOfDay - other.secondsOfDay);
  }

  /** True if this time equals other (same day and second). */
  equals(other: JulianDate): boolean {
    return this.dayNumber === other.dayNumber
        && this.secondsOfDay === other.secondsOfDay;
  }

  /** True when `left` and `right` denote the same instant (static form, Cesium parity). */
  static equals(left: JulianDate, right: JulianDate): boolean {
    return left.equals(right);
  }

  /** Three-way comparison: −1 when `left < right`, 0 when equal, +1 when `left > right`. */
  static compare(left: JulianDate, right: JulianDate): number {
    if (left.dayNumber < right.dayNumber) return -1;
    if (left.dayNumber > right.dayNumber) return 1;
    if (left.secondsOfDay < right.secondsOfDay) return -1;
    if (left.secondsOfDay > right.secondsOfDay) return 1;
    return 0;
  }

  /** True when `left` is strictly earlier than `right`. */
  static lessThan(left: JulianDate, right: JulianDate): boolean {
    return JulianDate.compare(left, right) < 0;
  }

  /** True when `left` is earlier than or equal to `right`. */
  static lessThanOrEquals(left: JulianDate, right: JulianDate): boolean {
    return JulianDate.compare(left, right) <= 0;
  }

  /** True when `left` is strictly later than `right`. */
  static greaterThan(left: JulianDate, right: JulianDate): boolean {
    return JulianDate.compare(left, right) > 0;
  }

  /** True when `left` is later than or equal to `right`. */
  static greaterThanOrEquals(left: JulianDate, right: JulianDate): boolean {
    return JulianDate.compare(left, right) >= 0;
  }
}

export default JulianDate;
