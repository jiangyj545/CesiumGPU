import { Event } from './Event';
import type { PropertyLike } from './CallbackProperty';

/**
 * ConstantProperty - A {@link PropertyLike} holding a single fixed value,
 * mirroring Cesium's `ConstantProperty`. It sits alongside
 * `CallbackProperty` and `SampledProperty` and is interchangeable with
 * raw values wherever Entity graphics accept `PropertyOrValue<T>`.
 *
 * `isConstant` is always true, so renderers may sample it once. Replacing the
 * value via {@link ConstantProperty.value} / {@link ConstantProperty.setValue}
 * raises `definitionChanged`.
 *
 * ```typescript
 * const color = new ConstantProperty(new Color(1, 0, 0, 1));
 * ```
 */
export class ConstantProperty<T> implements PropertyLike<T> {
  /** Always `true`: the value never changes by itself. */
  readonly isConstant = true;

  /** Raised when the wrapped value is replaced. */
  readonly definitionChanged: Event<[ConstantProperty<T>]> = new Event();

  private _value: T;

  constructor(value: T) {
    this._value = value;
  }

  /** The wrapped value. */
  get value(): T {
    return this._value;
  }

  set value(value: T) {
    if (Object.is(value, this._value)) return;
    this._value = value;
    this.definitionChanged.raiseEvent(this);
  }

  /** The wrapped value; `time` is ignored (present for {@link PropertyLike} compatibility). */
  getValue(_time?: unknown): T {
    return this._value;
  }

  /** Replace the wrapped value (alias of the {@link ConstantProperty.value} setter). */
  setValue(value: T): void {
    this.value = value;
  }

  /** True when `other` is a ConstantProperty wrapping the same value (`Object.is`). */
  equals(other: unknown): boolean {
    return other instanceof ConstantProperty && Object.is(other._value, this._value);
  }
}

export default ConstantProperty;
