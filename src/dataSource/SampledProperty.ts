import { Cartesian2 } from '../math/Cartesian2';
import { Cartesian3 } from '../math/Cartesian3';
import { Color } from '../math/Color';
import { JulianDate } from '../math/JulianDate';
import { Quaternion } from '../math/Quaternion';
import { Event } from './Event';
import type { PropertyLike } from './CallbackProperty';

/**
 * Packing strategy converting a sampled value of type `T` to / from a flat
 * array of `components` numbers (the representation interpolation runs on).
 *
 * @typeParam T - Value type (number, Cartesian2/3, Quaternion, Color, ...).
 */
export interface PropertyPacker<T> {
  /** Number of numeric components per value. */
  readonly components: number;
  /** Write `value`'s components into `array` starting at `startingIndex`. */
  pack(value: T, array: number[], startingIndex: number): void;
  /** Read a value from `array` starting at `startingIndex`. */
  unpack(array: readonly number[], startingIndex: number, result?: T): T;
  /**
   * Optional post-interpolation normaliser, called on the unpacked component
   * array before {@link unpack} (quaternions must stay unit length after
   * linear / Lagrange / Hermite interpolation). It may rewrite `components`
   * in place; return `false` when the input was degenerate (e.g. zero
   * magnitude) and a fallback value was written instead, in which case
   * {@link SampledProperty} warns once. Custom packers may omit this hook.
   */
  readonly normalize?: (components: number[]) => boolean;
}

/** Packer for a bare `number` (1 component). */
export const numberPacker: PropertyPacker<number> = {
  components: 1,
  pack(value, array, startingIndex) {
    array[startingIndex] = value;
  },
  unpack(array, startingIndex) {
    return array[startingIndex];
  },
};

/** Packer for {@link Cartesian2} (`x, y`). */
export const cartesian2Packer: PropertyPacker<Cartesian2> = {
  components: 2,
  pack(value, array, startingIndex) {
    array[startingIndex] = value.x;
    array[startingIndex + 1] = value.y;
  },
  unpack(array, startingIndex) {
    return new Cartesian2(array[startingIndex], array[startingIndex + 1]);
  },
};

/** Packer for {@link Cartesian3} (`x, y, z`). */
export const cartesian3Packer: PropertyPacker<Cartesian3> = {
  components: 3,
  pack(value, array, startingIndex) {
    array[startingIndex] = value.x;
    array[startingIndex + 1] = value.y;
    array[startingIndex + 2] = value.z;
  },
  unpack(array, startingIndex) {
    return new Cartesian3(array[startingIndex], array[startingIndex + 1], array[startingIndex + 2]);
  },
};

/** Packer for {@link Quaternion} (`x, y, z, w`); outputs are re-normalised to unit length. */
export const quaternionPacker: PropertyPacker<Quaternion> = {
  components: 4,
  pack(value, array, startingIndex) {
    array[startingIndex] = value.x;
    array[startingIndex + 1] = value.y;
    array[startingIndex + 2] = value.z;
    array[startingIndex + 3] = value.w;
  },
  unpack(array, startingIndex) {
    return new Quaternion(
      array[startingIndex],
      array[startingIndex + 1],
      array[startingIndex + 2],
      array[startingIndex + 3]
    );
  },
  normalize(components) {
    const x = components[0];
    const y = components[1];
    const z = components[2];
    const w = components[3];
    const mag = Math.sqrt(x * x + y * y + z * z + w * w);
    if (!(mag > 0) || !Number.isFinite(mag)) {
      // Degenerate (e.g. midpoint of antipodal samples): fall back to identity.
      components[0] = 0;
      components[1] = 0;
      components[2] = 0;
      components[3] = 1;
      return false;
    }
    components[0] = x / mag;
    components[1] = y / mag;
    components[2] = z / mag;
    components[3] = w / mag;
    return true;
  },
};

/** Packer for {@link Color} (`red, green, blue, alpha`). */
export const colorPacker: PropertyPacker<Color> = {
  components: 4,
  pack(value, array, startingIndex) {
    array[startingIndex] = value.red;
    array[startingIndex + 1] = value.green;
    array[startingIndex + 2] = value.blue;
    array[startingIndex + 3] = value.alpha;
  },
  unpack(array, startingIndex) {
    return new Color(
      array[startingIndex],
      array[startingIndex + 1],
      array[startingIndex + 2],
      array[startingIndex + 3]
    );
  },
};

/** Built-in packers keyed by value family, for `new SampledProperty(PropertyPackers.cartesian3)`. */
export const PropertyPackers = {
  number: numberPacker,
  cartesian2: cartesian2Packer,
  cartesian3: cartesian3Packer,
  quaternion: quaternionPacker,
  color: colorPacker,
} as const;

/** Supported interpolation algorithms (Cesium naming). */
export type InterpolationAlgorithm = 'linear' | 'lagrange' | 'hermite';

/** Options accepted by {@link SampledProperty.setInterpolationOptions}. */
export interface InterpolationOptions {
  /**
   * - `'linear'` (default): piecewise linear (= 1st-degree Lagrange).
   * - `'lagrange'`: Lagrange polynomial through the `degree + 1` samples
   *   nearest to the requested time.
   * - `'hermite'`: cubic Hermite spline per segment, tangents from finite
   *   differences of the neighbouring samples (`degree` is ignored).
   */
  interpolationAlgorithm?: InterpolationAlgorithm;
  /**
   * Polynomial degree for `'lagrange'` (samples used = `degree + 1`, default
   * 2). Ignored by `'linear'` and `'hermite'`. Must be an integer ≥ 1.
   */
  interpolationDegree?: number;
}

/**
 * SampledProperty - A time-varying value defined by time-tagged samples,
 * mirroring Cesium's `SampledProperty` (documented subset).
 *
 * Semantics (engine contract, differs from CesiumJS on out-of-range times):
 * - Samples are kept sorted by time; `addSample` at an existing time replaces
 *   that sample.
 * - `getValue(time)` **clamps to the nearest endpoint sample** outside the
 *   sampled range (CesiumJS returns undefined) — an entity is never left
 *   with an undefined position before its first or after its last sample.
 * - `getValue()` with no time returns the **first** sample (static evaluation
 *   when no clock is bound).
 * - `getValue(number)` interprets the number as **seconds relative to the
 *   first sample** (`firstSampleTime + seconds`).
 * - `getValue(JulianDate)` evaluates at that absolute time.
 * - Interpolation: `'linear'` is piecewise linear; `'lagrange'` uses the
 *   `degree + 1` samples nearest the time; `'hermite'` is a cubic Hermite
 *   spline with finite-difference tangents. All pass through the samples.
 *
 * ```typescript
 * const position = new SampledProperty<Cartesian3>(PropertyPackers.cartesian3);
 * const t0 = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
 * position.addSample(t0, new Cartesian3(1, 0, 0));
 * position.addSample(t0.addSeconds(10), new Cartesian3(0, 1, 0));
 * position.getValue(t0.addSeconds(5));   // midpoint
 * entity.position = position;
 * ```
 *
 * @typeParam T - Value type; described by the supplied {@link PropertyPacker}.
 */
export class SampledProperty<T> implements PropertyLike<T> {
  /**
   * Raised when the samples or interpolation options change. Per-frame time
   * changes are NOT raised — consumers poll {@link getValue} each frame.
   */
  readonly definitionChanged: Event<[SampledProperty<T>]> = new Event();

  private readonly _packer: PropertyPacker<T>;
  private readonly _times: JulianDate[] = [];
  /** Packed sample components, parallel to `_times`. */
  private readonly _values: number[][] = [];
  private _algorithm: InterpolationAlgorithm = 'linear';
  /** Explicit Lagrange degree; undefined = algorithm default (2 for lagrange). */
  private _degree: number | undefined;
  /** One-shot warning flag for degenerate normalized outputs (e.g. zero quaternion). */
  private _warnedDegenerate = false;

  /**
   * @param packer - Converts `T` to / from a flat numeric array (one of
   *   {@link PropertyPackers} or a custom {@link PropertyPacker}).
   * @throws when `packer` is missing or malformed.
   */
  constructor(packer: PropertyPacker<T>) {
    if (
      !packer ||
      !Number.isInteger(packer.components) ||
      packer.components <= 0 ||
      typeof packer.pack !== 'function' ||
      typeof packer.unpack !== 'function'
    ) {
      throw new Error('SampledProperty: a valid PropertyPacker ({ components, pack, unpack }) is required');
    }
    this._packer = packer;
  }

  /** Always false: a sampled value changes with time (renderers poll it per frame). */
  get isConstant(): false {
    return false;
  }

  /** Number of samples currently stored. */
  get numberOfSamples(): number {
    return this._times.length;
  }

  /** Current interpolation algorithm. */
  get interpolationAlgorithm(): InterpolationAlgorithm {
    return this._algorithm;
  }

  /** Explicit Lagrange degree, or undefined when the algorithm default applies. */
  get interpolationDegree(): number | undefined {
    return this._degree;
  }

  /** Read-only view of the sample times (sorted ascending). */
  get times(): readonly JulianDate[] {
    return this._times;
  }

  /**
   * Add (or replace) a sample.
   *
   * @param time  - Absolute sample time.
   * @param value - Sample value; every packed component must be a finite number.
   * @throws when `time` is not a JulianDate, `value` is missing, or a packed
   *   component is not finite.
   */
  addSample(time: JulianDate, value: T): void {
    if (!(time instanceof JulianDate)) {
      throw new Error('SampledProperty.addSample: time must be a JulianDate');
    }
    if (value === undefined || value === null) {
      throw new Error('SampledProperty.addSample: value is required');
    }
    const packed = new Array<number>(this._packer.components).fill(0);
    this._packer.pack(value, packed, 0);
    for (let i = 0; i < packed.length; i++) {
      if (!Number.isFinite(packed[i])) {
        throw new Error(`SampledProperty.addSample: value component ${i} is not a finite number`);
      }
    }
    let index = 0;
    while (index < this._times.length && JulianDate.lessThan(this._times[index], time)) index++;
    if (index < this._times.length && JulianDate.equals(this._times[index], time)) {
      this._values[index] = packed;
    } else {
      this._times.splice(index, 0, time.clone());
      this._values.splice(index, 0, packed);
    }
    this.definitionChanged.raiseEvent(this);
  }

  /**
   * Remove the samples whose times equal an entry of `times`. Times that do
   * not match any sample are ignored.
   */
  removeSamples(times: JulianDate[]): void {
    if (!Array.isArray(times)) {
      throw new Error('SampledProperty.removeSamples: expected an array of JulianDate');
    }
    let removed = false;
    for (const time of times) {
      const index = this._times.findIndex((sample) => JulianDate.equals(sample, time));
      if (index !== -1) {
        this._times.splice(index, 1);
        this._values.splice(index, 1);
        removed = true;
      }
    }
    if (removed) this.definitionChanged.raiseEvent(this);
  }

  /**
   * Replace the interpolation algorithm / degree. Raises `definitionChanged`
   * only when a value actually changes.
   *
   * @throws when the algorithm name is unknown or the degree is not an
   *   integer ≥ 1.
   */
  setInterpolationOptions(options: InterpolationOptions = {}): void {
    let changed = false;
    const algorithm = options.interpolationAlgorithm;
    if (algorithm !== undefined) {
      if (algorithm !== 'linear' && algorithm !== 'lagrange' && algorithm !== 'hermite') {
        throw new Error(`SampledProperty.setInterpolationOptions: unknown interpolationAlgorithm "${String(algorithm)}"`);
      }
      if (algorithm !== this._algorithm) {
        this._algorithm = algorithm;
        changed = true;
      }
    }
    const degree = options.interpolationDegree;
    if (degree !== undefined) {
      if (!Number.isFinite(degree) || degree < 1) {
        throw new Error('SampledProperty.setInterpolationOptions: interpolationDegree must be a number >= 1');
      }
      const rounded = Math.floor(degree);
      if (rounded !== this._degree) {
        this._degree = rounded;
        changed = true;
      }
    }
    if (changed) this.definitionChanged.raiseEvent(this);
  }

  /**
   * Evaluate the property at `time`.
   *
   * - `undefined` → value of the first sample (static evaluation without a clock).
   * - `number` → seconds relative to the first sample.
   * - `JulianDate` → that absolute time.
   *
   * Outside the sampled range the nearest endpoint sample is returned.
   *
   * @throws when the property has no samples, or `time` is neither a finite
   *   number nor a JulianDate.
   */
  getValue(time?: JulianDate | number): T {
    const count = this._times.length;
    if (time === undefined) {
      if (count === 0) {
        throw new Error('SampledProperty.getValue: no samples have been added');
      }
      return this._unpack(this._values[0]);
    }
    let target: JulianDate;
    if (typeof time === 'number') {
      if (!Number.isFinite(time)) {
        throw new Error('SampledProperty.getValue: numeric time must be finite');
      }
      if (count === 0) {
        throw new Error('SampledProperty.getValue: no samples have been added');
      }
      target = this._times[0].addSeconds(time);
    } else if (time instanceof JulianDate) {
      if (count === 0) {
        throw new Error('SampledProperty.getValue: no samples have been added');
      }
      target = time;
    } else {
      throw new Error('SampledProperty.getValue: time must be a JulianDate or seconds relative to the first sample');
    }

    // Single sample / clamped endpoints.
    if (count === 1 || JulianDate.lessThanOrEquals(target, this._times[0])) {
      return this._unpack(this._values[0]);
    }
    if (JulianDate.greaterThanOrEquals(target, this._times[count - 1])) {
      return this._unpack(this._values[count - 1]);
    }

    // Locate the segment [i, i + 1] with times[i] <= target < times[i + 1].
    let lo = 0;
    let hi = count - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (JulianDate.lessThanOrEquals(this._times[mid], target)) lo = mid;
      else hi = mid;
    }
    const i = lo;
    const span = this._times[i + 1].secondsDifference(this._times[i]);
    const dt = target.secondsDifference(this._times[i]);
    const components = this._packer.components;

    if (this._algorithm === 'lagrange') {
      // Nearest `degree + 1` samples around the segment, clamped to the ends.
      const degree = this._degree ?? 2;
      const windowSize = Math.min(Math.max(degree, 1) + 1, count);
      const start = Math.max(0, Math.min(count - windowSize, i - Math.floor((windowSize - 1) / 2)));
      return this._unpack(this._lagrange(start, windowSize, target));
    }
    if (this._algorithm === 'hermite') {
      return this._unpack(this._hermite(i, dt, span));
    }
    // linear: first-order Lagrange = v0 + (v1 - v0) * dt / span
    const s = span > 0 ? dt / span : 0;
    const v0 = this._values[i];
    const v1 = this._values[i + 1];
    const out = new Array<number>(components);
    for (let c = 0; c < components; c++) {
      out[c] = v0[c] + (v1[c] - v0[c]) * s;
    }
    return this._unpack(out);
  }

  /** Unpack a component array into the user-facing value type (normalising when the packer asks for it). */
  private _unpack(components: readonly number[]): T {
    const normalize = this._packer.normalize;
    if (normalize === undefined) return this._packer.unpack(components, 0);
    // Copy so stored sample arrays (`_values[i]`) are never mutated in place.
    const copy = components.slice();
    if (!normalize(copy) && !this._warnedDegenerate) {
      this._warnedDegenerate = true;
      console.warn('SampledProperty: interpolated value is degenerate (zero magnitude); using the packer fallback value');
    }
    return this._packer.unpack(copy, 0);
  }

  /**
   * Lagrange interpolation through the window of `size` samples starting at
   * `start`, evaluated at `target`. Times are expressed relative to the first
   * window sample so the basis denominators stay small.
   */
  private _lagrange(start: number, size: number, target: JulianDate): number[] {
    const components = this._packer.components;
    const base = this._times[start];
    const t = target.secondsDifference(base);
    const xs = new Array<number>(size);
    for (let m = 0; m < size; m++) {
      xs[m] = this._times[start + m].secondsDifference(base);
    }
    const out = new Array<number>(components).fill(0);
    for (let j = 0; j < size; j++) {
      let basis = 1;
      for (let m = 0; m < size; m++) {
        if (m === j) continue;
        const denom = xs[j] - xs[m];
        if (denom === 0) {
          // Duplicate sample times cannot occur (addSample replaces), but a
          // zero denominator would poison every component with NaN.
          basis = 0;
          break;
        }
        basis *= (t - xs[m]) / denom;
      }
      if (basis === 0) continue;
      const v = this._values[start + j];
      for (let c = 0; c < components; c++) out[c] += v[c] * basis;
    }
    return out;
  }

  /**
   * Cubic Hermite interpolation on segment [i, i + 1]: endpoint values plus
   * finite-difference tangents from the neighbouring samples.
   *
   * Tangents (value units per second):
   * - `m0 = (v[i+1] - v[i-1]) / (t[i+1] - t[i-1])` when a previous sample
   *   exists, otherwise the segment secant `(v[i+1] - v[i]) / span`;
   * - `m1 = (v[i+2] - v[i]) / (t[i+2] - t[i])` when a next sample exists,
   *   otherwise the segment secant.
   */
  private _hermite(i: number, dt: number, span: number): number[] {
    const components = this._packer.components;
    const s = span > 0 ? dt / span : 0;
    const s2 = s * s;
    const s3 = s2 * s;
    const h00 = 2 * s3 - 3 * s2 + 1;
    const h10 = s3 - 2 * s2 + s;
    const h01 = -2 * s3 + 3 * s2;
    const h11 = s3 - s2;
    const v0 = this._values[i];
    const v1 = this._values[i + 1];
    const out = new Array<number>(components);

    const hasPrev = i > 0;
    const hasNext = i + 2 < this._times.length;
    const spanPrev = hasPrev ? this._times[i + 1].secondsDifference(this._times[i - 1]) : 0;
    const spanNext = hasNext ? this._times[i + 2].secondsDifference(this._times[i]) : 0;

    for (let c = 0; c < components; c++) {
      const m0 = hasPrev && spanPrev > 0
        ? (v1[c] - this._values[i - 1][c]) / spanPrev
        : (span > 0 ? (v1[c] - v0[c]) / span : 0);
      const m1 = hasNext && spanNext > 0
        ? (this._values[i + 2][c] - v0[c]) / spanNext
        : (span > 0 ? (v1[c] - v0[c]) / span : 0);
      out[c] = h00 * v0[c] + h10 * span * m0 + h01 * v1[c] + h11 * span * m1;
    }
    return out;
  }
}

export default SampledProperty;
