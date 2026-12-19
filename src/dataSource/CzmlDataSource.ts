import { Cartesian2 } from '../math/Cartesian2';
import { Cartesian3 } from '../math/Cartesian3';
import { Color } from '../math/Color';
import { JulianDate } from '../math/JulianDate';
import { Quaternion } from '../math/Quaternion';
import { DistanceDisplayCondition, VerticalOrigin } from './BillboardStyle';
import type { HorizontalOrigin, LabelStyle } from './BillboardStyle';
import type { PropertyOrValue } from './CallbackProperty';
import { Entity } from './Entity';
import type {
  BillboardGraphics,
  CylinderGraphics,
  EntityOptions,
  LabelGraphics,
  ModelGraphics,
  PathGraphics,
  PointGraphics,
  PolygonGraphics,
  PolygonHierarchy,
  PolylineGraphics,
} from './Entity';
import { EntityCollection } from './EntityCollection';
import { PropertyPackers, SampledProperty } from './SampledProperty';
import type { PropertyPacker } from './SampledProperty';
import { TimeInterval } from './TimeInterval';
import { TimeIntervalCollection } from './TimeIntervalCollection';

/**
 * CzmlDataSource - loads CZML (Cesium Markup Language) documents into a
 * collection of {@link Entity} instances, mirroring Cesium's
 * `CzmlDataSource` (documented subset, see below).
 *
 * Supported:
 * - packets merged by `id` (later packets override earlier top-level keys);
 * - `document` packet: `name` and `clock` (`interval` / `currentTime` /
 *   `multiplier` / `step`) parsed into {@link CzmlDataSource.clock};
 * - `position`: constant `cartographicDegrees` / `cartographic` / `cartesian`,
 *   or sampled (`epoch` + `[t, ...]` tuples) via {@link SampledProperty}
 *   (linear / Lagrange / Hermite interpolation, `interpolationAlgorithm` and
 *   `interpolationDegree` forwarded);
 * - `orientation`: constant or sampled `unitQuaternion`;
 * - `availability`: `'start/stop'` ISO 8601 string (or array of them);
 * - graphics: `point`, `billboard`, `label`, `polyline` (constant
 *   `cartographicDegrees` positions; only `solidColor` material), `polygon`
 *   (`positions` / `holes` / `height`), `model` (`gltf` URI / `scale` /
 *   `minimumPixelSize`), `cylinder`, `path`;
 * - colours: `{ rgba: [r, g, b, a] }` (0-255), `{ rgbaf: [...] }` (0-1),
 *   raw `[r, g, b, (a)]` arrays and CSS hex / `rgb()` strings;
 * - constant `show`, constant `properties` and `description`.
 *
 * Positions keep their height (unlike {@link GeoJsonDataSource}, which drops
 * it): geographic input becomes a unit direction times
 * `1 + height / EARTH_SCALE`; `cartesian` (ECEF metres) is divided by
 * `EARTH_SCALE`.
 *
 * Everything not listed above (e.g. `reference` properties, sampled `show`,
 * sampled `polyline.positions`, `extrudedHeight`, image/grid/stripe
 * materials, `ellipse`, streaming packet updates) is **not supported**: the
 * member is skipped and a message is appended to {@link CzmlDataSource.warnings}
 * (never silently dropped).
 */
export interface CzmlDataSourceClock {
  /** Raw `interval` string `'start/stop'` (ISO 8601) as written in the document packet. */
  interval?: string;
  /** Raw `currentTime` ISO 8601 string as written in the document packet. */
  currentTime?: string;
  /** Clock speed multiplier (CZML default 1). */
  multiplier?: number;
  /** `step` as written: seconds (number) or a CZML step mode string (e.g. `'SYSTEM_CLOCK_MULTIPLIER'`). */
  step?: number | string;
  /** Parsed start of `interval` (present only when `interval` is a valid ISO 8601 pair). */
  start?: JulianDate;
  /** Parsed stop of `interval`. */
  stop?: JulianDate;
  /** Parsed `currentTime`. */
  current?: JulianDate;
}

/** Options for {@link CzmlDataSource.load} / {@link CzmlDataSource.loadString}. */
export interface CzmlLoadOptions {
  /**
   * Name of the data source. Precedence: `options.name` > the `document`
   * packet `name` > the URL file name > `'CZML'`.
   */
  name?: string;
  /**
   * Clock object filled from the `document` packet and used as
   * {@link CzmlDataSource.clock}. Fields present in the document overwrite
   * the values on this object; fields absent from the document keep their
   * prior values. When omitted, a fresh object is created only if the
   * document defines a `clock`.
   */
  clock?: CzmlDataSourceClock;
}

/** Result of the exported pure function {@link czmlToEntities}. */
export interface CzmlParseResult {
  /** Name from the `document` packet (`undefined` when absent). */
  name?: string;
  /**
   * The clock object: the `clock` argument when one was passed in (mutated in
   * place from the document), otherwise a fresh object when the document
   * defines a `clock`, otherwise `undefined`.
   */
  clock?: CzmlDataSourceClock;
  /** Warnings for skipped / unsupported / malformed members (never thrown). */
  warnings: string[];
}

/** One `(time, value)` pair queued for a {@link SampledProperty}. */
interface TimeSample<T> {
  time: JulianDate;
  value: T;
}

/** Interpolation options forwarded to {@link SampledProperty.setInterpolationOptions}. */
interface CzmlInterpolation {
  interpolationAlgorithm?: 'linear' | 'lagrange' | 'hermite';
  interpolationDegree?: number;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

/** Parse an optional finite number; warns when present but invalid. */
function parseNumber(value: unknown, warnings: string[], label: string): number | undefined {
  if (value === undefined || value === null) return undefined;
  if (isFiniteNumber(value)) return value;
  warnings.push(`${label}: expected a finite number, ignored`);
  return undefined;
}

/** Warn once per unknown member of a CZML object (never silently dropped). */
function warnUnknownFields(
  raw: Record<string, unknown>,
  supported: readonly string[],
  warnings: string[],
  label: string
): void {
  for (const key of Object.keys(raw)) {
    if (!supported.includes(key)) {
      warnings.push(`${label}: unsupported CZML field '${key}', ignored`);
    }
  }
}

/**
 * Convert geographic degrees + metres to the engine's normalised ECEF
 * convention **keeping the height**: unit direction times
 * `1 + height / EARTH_SCALE` (same formula as `visualizer-spike.ts`).
 */
function lonLatToNormalized(lon: number, lat: number, height: number): Cartesian3 {
  const dir = Cartesian3.normalize(Cartesian3.fromDegrees(lon, lat, 0), new Cartesian3());
  const scale = 1 + height / Cartesian3.EARTH_RADIUS;
  return new Cartesian3(dir.x * scale, dir.y * scale, dir.z * scale);
}

/** Convert CZML `cartesian` (ECEF metres) to normalised ECEF, keeping the height. */
function ecefMetresToNormalized(x: number, y: number, z: number): Cartesian3 {
  const inv = 1 / Cartesian3.EARTH_RADIUS;
  return new Cartesian3(x * inv, y * inv, z * inv);
}

/** `[lon, lat, height]` tuple from a CZML cartographic tuple (radians variant converted). */
function toLonLatDegrees(values: readonly number[], radians: boolean): [number, number, number] {
  if (!radians) return [values[0], values[1], values[2] ?? 0];
  const toDeg = 180 / Math.PI;
  return [values[0] * toDeg, values[1] * toDeg, values[2] ?? 0];
}

/** Parse an optional finite number array; warns when present but invalid. */
function toNumberArray(value: unknown, warnings: string[], label: string): number[] | undefined {
  if (value === undefined || value === null) return undefined;
  if (!Array.isArray(value) || !value.every(isFiniteNumber)) {
    warnings.push(`${label}: expected an array of finite numbers, ignored`);
    return undefined;
  }
  return value as number[];
}

/** Parse an ISO 8601 date string into a {@link JulianDate}; warns when invalid. */
function parseIsoDate(value: unknown, warnings: string[], label: string): JulianDate | undefined {
  if (typeof value !== 'string' || value.trim().length === 0) {
    warnings.push(`${label}: expected an ISO 8601 string, ignored`);
    return undefined;
  }
  let date: JulianDate;
  try {
    date = JulianDate.fromIso8601(value);
  } catch (error) {
    warnings.push(`${label}: invalid ISO 8601 '${value}' (${error instanceof Error ? error.message : String(error)}), ignored`);
    return undefined;
  }
  if (!Number.isFinite(date.dayNumber) || !Number.isFinite(date.secondsOfDay)) {
    warnings.push(`${label}: invalid ISO 8601 '${value}', ignored`);
    return undefined;
  }
  return date;
}

/**
 * Parse a CZML colour: `{ rgba: [r, g, b, (a)] }` (0-255), `{ rgbaf: [...] }`
 * (0-1), raw `[r, g, b, (a)]` number array, or a CSS hex / `rgb()` /
 * `rgba()` string. Returns undefined (with a warning) for unrecognised input.
 */
function parseCzmlColor(value: unknown, warnings: string[], label: string): Color | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value === 'string') {
    const css = value.trim();
    if (/^#[0-9a-fA-F]{3,8}$/.test(css) || /^rgba?\(\s*[\d.]+\s*,\s*[\d.]+\s*,\s*[\d.]+\s*(,\s*[\d.]+\s*)?\)$/i.test(css)) {
      return Color.fromCssColorString(css);
    }
    warnings.push(`${label}: unsupported colour string '${value}', ignored`);
    return undefined;
  }
  if (Array.isArray(value) && value.length >= 3 && value.length <= 4 && value.every(isFiniteNumber)) {
    return Color.fromBytes(value[0], value[1], value[2], value.length === 4 ? value[3] : 255);
  }
  if (isObject(value)) {
    if (Array.isArray(value.rgba) && value.rgba.length >= 3 && value.rgba.length <= 4 && value.rgba.every(isFiniteNumber)) {
      const c = value.rgba;
      return Color.fromBytes(c[0], c[1], c[2], c.length === 4 ? c[3] : 255);
    }
    if (Array.isArray(value.rgbaf) && value.rgbaf.length >= 3 && value.rgbaf.length <= 4 && value.rgbaf.every(isFiniteNumber)) {
      const f = value.rgbaf;
      return new Color(f[0], f[1], f[2], f.length === 4 ? f[3] : 1);
    }
  }
  warnings.push(`${label}: unsupported colour, ignored`);
  return undefined;
}

/**
 * Parse a CZML material: only `solidColor` is supported
 * (`material.solidColor.color`). Any other material type is warned and the
 * fallback colour is used so the entity still renders.
 */
function parseMaterialColor(
  raw: unknown,
  warnings: string[],
  label: string,
  fallback: Color
): Color {
  if (raw === undefined || raw === null) return fallback.clone();
  if (!isObject(raw)) {
    warnings.push(`${label}.material: expected an object, using fallback colour`);
    return fallback.clone();
  }
  if (isObject(raw.solidColor)) {
    const parsed = parseCzmlColor(raw.solidColor.color, warnings, `${label}.material.solidColor.color`);
    return parsed ?? fallback.clone();
  }
  const keys = Object.keys(raw);
  warnings.push(
    `${label}.material: unsupported material type '${keys.length > 0 ? keys[0] : 'unknown'}' (only solidColor is supported), using fallback colour`
  );
  return fallback.clone();
}

/** Build a {@link SampledProperty} from unordered samples, dropping duplicates. */
function createSampledProperty<T>(
  packer: PropertyPacker<T>,
  samples: TimeSample<T>[],
  interpolation: CzmlInterpolation | undefined,
  warnings: string[],
  label: string
): SampledProperty<T> | undefined {
  if (samples.length === 0) {
    warnings.push(`${label}: no valid samples, ignored`);
    return undefined;
  }
  samples.sort((a, b) => a.time.secondsDifference(b.time));
  const property = new SampledProperty<T>(packer);
  if (interpolation) {
    property.setInterpolationOptions({ ...interpolation });
  }
  let previous: JulianDate | undefined;
  for (const sample of samples) {
    if (previous !== undefined && sample.time.secondsDifference(previous) === 0) {
      warnings.push(`${label}: duplicate sample time dropped`);
      continue;
    }
    property.addSample(sample.time, sample.value);
    previous = sample.time;
  }
  return property;
}

/** Parse `interpolationAlgorithm` / `interpolationDegree` (LINEAR/LAGRANGE/HERMITE + degree >= 1). */
function parseInterpolation(
  raw: Record<string, unknown>,
  warnings: string[],
  label: string
): CzmlInterpolation | undefined {
  const options: CzmlInterpolation = {};
  const algorithm = raw.interpolationAlgorithm;
  if (algorithm !== undefined) {
    if (typeof algorithm === 'string') {
      const key = algorithm.toUpperCase();
      if (key === 'LINEAR') {
        options.interpolationAlgorithm = 'linear';
      } else if (key === 'LAGRANGE') {
        options.interpolationAlgorithm = 'lagrange';
      } else if (key === 'HERMITE') {
        options.interpolationAlgorithm = 'hermite';
      } else {
        warnings.push(`${label}.interpolationAlgorithm: unsupported value '${algorithm}', using default`);
      }
    } else {
      warnings.push(`${label}.interpolationAlgorithm: expected a string, using default`);
    }
  }
  const degree = raw.interpolationDegree;
  if (degree !== undefined) {
    if (isFiniteNumber(degree) && Number.isInteger(degree) && degree >= 1) {
      options.interpolationDegree = degree;
    } else {
      warnings.push(`${label}.interpolationDegree: expected an integer >= 1, using default`);
    }
  }
  return Object.keys(options).length > 0 ? options : undefined;
}

/** CZML default epoch when a sampled value omits `epoch` (J2000 noon UTC). */
const CZML_DEFAULT_EPOCH_ISO = '2000-01-01T12:00:00Z';

/**
 * Parse a CZML `position` member into a constant `Cartesian3` or a sampled
 * {@link SampledProperty} (stride 4: `epoch` seconds + coordinate tuple).
 */
function buildPositionProperty(
  raw: unknown,
  warnings: string[],
  label: string
): PropertyOrValue<Cartesian3> | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (typeof raw.reference === 'string') {
    warnings.push(`${label}: unsupported CZML 'reference' property (ReferenceProperty), ignored`);
    return undefined;
  }
  const kinds = (['cartographicDegrees', 'cartographic', 'cartesian'] as const).filter(
    (kind) => kind in raw
  );
  if (kinds.length === 0) {
    warnings.push(`${label}: no supported coordinates (cartographicDegrees / cartographic / cartesian), ignored`);
    return undefined;
  }
  if (kinds.length > 1) {
    warnings.push(`${label}: multiple coordinate lists given, using '${kinds[0]}'`);
  }
  const kind = kinds[0];
  const radians = kind === 'cartographic';
  const values = toNumberArray(raw[kind], warnings, `${label}.${kind}`);
  if (!values || values.length === 0) {
    if (values !== undefined) warnings.push(`${label}.${kind}: empty coordinate list, ignored`);
    return undefined;
  }
  const hasEpoch = raw.epoch !== undefined;
  let epoch = hasEpoch ? parseIsoDate(raw.epoch, warnings, `${label}.epoch`) : undefined;
  if (hasEpoch && epoch === undefined) return undefined;
  if (!hasEpoch && values.length > 3) {
    // CZML sampled arrays without `epoch` use the J2000 default epoch.
    epoch = JulianDate.fromIso8601(CZML_DEFAULT_EPOCH_ISO);
    warnings.push(`${label}: sampled values omit 'epoch', using default ${CZML_DEFAULT_EPOCH_ISO}`);
  }
  if (epoch === undefined) {
    // Constant form.
    if (kind === 'cartesian') {
      if (values.length !== 3) {
        warnings.push(`${label}.cartesian: expected [x, y, z], ignored`);
        return undefined;
      }
      return ecefMetresToNormalized(values[0], values[1], values[2]);
    }
    if (values.length < 2 || values.length > 3) {
      warnings.push(`${label}.${kind}: expected [lon, lat] or [lon, lat, height], ignored`);
      return undefined;
    }
    const lonLat = toLonLatDegrees(values, radians);
    return lonLatToNormalized(lonLat[0], lonLat[1], lonLat[2]);
  }
  // Sampled form: [t, a, b, c] tuples (cartographic) or [t, x, y, z] (cartesian).
  const stride = 4;
  if (values.length % stride !== 0) {
    warnings.push(`${label}.${kind}: length ${values.length} is not a multiple of ${stride}, trailing values ignored`);
  }
  const count = Math.floor(values.length / stride);
  const samples: TimeSample<Cartesian3>[] = [];
  for (let i = 0; i < count; i++) {
    const offset = i * stride;
    if (kind === 'cartesian') {
      samples.push({
        time: epoch.addSeconds(values[offset]),
        value: ecefMetresToNormalized(values[offset + 1], values[offset + 2], values[offset + 3]),
      });
    } else {
      const lonLat = toLonLatDegrees(values.slice(offset + 1, offset + 4), radians);
      samples.push({
        time: epoch.addSeconds(values[offset]),
        value: lonLatToNormalized(lonLat[0], lonLat[1], lonLat[2]),
      });
    }
  }
  return createSampledProperty(
    PropertyPackers.cartesian3,
    samples,
    parseInterpolation(raw, warnings, label),
    warnings,
    label
  );
}

/** Normalise a quaternion sample; warns on zero magnitude. */
function normalizeQuat(values: readonly number[], warnings: string[], label: string): Quaternion | undefined {
  const q = new Quaternion(values[0], values[1], values[2], values[3]);
  const mag2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  if (!(mag2 > 0)) {
    warnings.push(`${label}: zero-magnitude quaternion, ignored`);
    return undefined;
  }
  return Quaternion.normalize(q, new Quaternion());
}

/** Parse a CZML `orientation` member (constant or sampled `unitQuaternion`). */
function buildOrientationProperty(
  raw: unknown,
  warnings: string[],
  label: string
): PropertyOrValue<Quaternion> | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (typeof raw.reference === 'string') {
    warnings.push(`${label}: unsupported CZML 'reference' property (ReferenceProperty), ignored`);
    return undefined;
  }
  const kind = 'unitQuaternion' in raw ? 'unitQuaternion' : 'quaternion' in raw ? 'quaternion' : undefined;
  if (kind === undefined) {
    warnings.push(`${label}: no supported orientation values (unitQuaternion), ignored`);
    return undefined;
  }
  const values = toNumberArray(raw[kind], warnings, `${label}.${kind}`);
  if (!values || values.length === 0) return undefined;
  const hasEpoch = raw.epoch !== undefined;
  let epoch = hasEpoch ? parseIsoDate(raw.epoch, warnings, `${label}.epoch`) : undefined;
  if (hasEpoch && epoch === undefined) return undefined;
  if (!hasEpoch && values.length > 4) {
    // CZML sampled arrays without `epoch` use the J2000 default epoch.
    epoch = JulianDate.fromIso8601(CZML_DEFAULT_EPOCH_ISO);
    warnings.push(`${label}: sampled values omit 'epoch', using default ${CZML_DEFAULT_EPOCH_ISO}`);
  }
  if (epoch === undefined) {
    if (values.length !== 4) {
      warnings.push(`${label}.${kind}: expected [x, y, z, w], ignored`);
      return undefined;
    }
    return normalizeQuat(values, warnings, label);
  }
  const stride = 5;
  if (values.length % stride !== 0) {
    warnings.push(`${label}.${kind}: length ${values.length} is not a multiple of ${stride}, trailing values ignored`);
  }
  const count = Math.floor(values.length / stride);
  const samples: TimeSample<Quaternion>[] = [];
  for (let i = 0; i < count; i++) {
    const offset = i * stride;
    const q = normalizeQuat(values.slice(offset + 1, offset + 5), warnings, `${label}.${kind}[${i}]`);
    if (q) samples.push({ time: epoch.addSeconds(values[offset]), value: q });
  }
  return createSampledProperty(
    PropertyPackers.quaternion,
    samples,
    parseInterpolation(raw, warnings, label),
    warnings,
    label
  );
}

/** Parse a CZML `availability` member into a {@link TimeIntervalCollection}. */
function parseAvailability(
  raw: unknown,
  warnings: string[],
  label: string
): TimeIntervalCollection | undefined {
  if (raw === undefined || raw === null) return undefined;
  const list = Array.isArray(raw) ? raw : [raw];
  const collection = new TimeIntervalCollection();
  let added = 0;
  for (const entry of list) {
    if (typeof entry !== 'string' || !entry.includes('/')) {
      warnings.push(`${label}: availability must be a 'start/stop' ISO 8601 string, ignored`);
      continue;
    }
    const parts = entry.split('/');
    const start = parseIsoDate(parts[0], warnings, `${label}.start`);
    const stop = parseIsoDate(parts[1], warnings, `${label}.stop`);
    if (!start || !stop) continue;
    try {
      const interval = TimeInterval.fromIso8601(entry);
      if (interval.isEmpty) {
        // Reversed endpoints (stop < start) parse to an empty interval; it would
        // make the entity permanently unavailable with no warning.
        warnings.push(`${label}: availability '${entry}' has stop before start, ignored`);
        continue;
      }
      collection.addInterval(interval);
      added++;
    } catch (error) {
      // Overlapping / malformed ranges skip this entry instead of failing the
      // whole document.
      warnings.push(
        `${label}: invalid availability '${entry}' (${error instanceof Error ? error.message : String(error)}), ignored`
      );
    }
  }
  return added > 0 ? collection : undefined;
}

/** Parse constant CZML `properties` (property bag); sampled/intervaled fields are warned and skipped. */
function parsePacketProperties(
  raw: unknown,
  warnings: string[],
  label: string
): Record<string, unknown> | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(raw)) {
    if (isObject(value) && ('epoch' in value || 'interval' in value)) {
      warnings.push(`${label}.${key}: unsupported sampled/intervaled CZML property, ignored`);
      continue;
    }
    out[key] = value;
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

/** Parse a constant boolean `show`; sampled / interval forms are warned. */
function parseShow(raw: unknown, warnings: string[], label: string): boolean | undefined {
  if (typeof raw === 'boolean') return raw;
  warnings.push(`${label}: unsupported sampled/interval 'show', ignored`);
  return undefined;
}

/** Returns true when the graphic is explicitly hidden by a constant `show: false`. */
function isGraphicHidden(raw: Record<string, unknown>, warnings: string[], label: string): boolean {
  const show = raw.show;
  if (show === undefined || show === null) return false;
  if (typeof show === 'boolean') return !show;
  warnings.push(`${label}.show: unsupported sampled/interval 'show', graphic kept`);
  return false;
}

/** Parse a CZML `distanceDisplayCondition` (`{ nearDistance, farDistance }`). */
function parseDisplayCondition(
  raw: unknown,
  warnings: string[],
  label: string
): DistanceDisplayCondition | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (!isObject(raw)) {
    warnings.push(`${label}.distanceDisplayCondition: expected an object, ignored`);
    return undefined;
  }
  const near = raw.nearDistance ?? raw.near;
  const far = raw.farDistance ?? raw.far;
  if (!isFiniteNumber(near) || !isFiniteNumber(far)) {
    warnings.push(`${label}.distanceDisplayCondition: expected numeric nearDistance/farDistance, ignored`);
    return undefined;
  }
  return new DistanceDisplayCondition(near, far);
}

/** Parse a CZML `pixelOffset` (`{ cartesian2: [x, y] }`, raw `[x, y]` or `{ x, y }`). */
function parsePixelOffset(raw: unknown, warnings: string[], label: string): Cartesian2 | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (Array.isArray(raw) && raw.length === 2 && raw.every(isFiniteNumber)) {
    return new Cartesian2(raw[0], raw[1]);
  }
  if (isObject(raw)) {
    const list = raw.cartesian2;
    if (Array.isArray(list) && list.length === 2 && list.every(isFiniteNumber)) {
      return new Cartesian2(list[0], list[1]);
    }
    if (isFiniteNumber(raw.x) && isFiniteNumber(raw.y)) {
      return new Cartesian2(raw.x, raw.y);
    }
  }
  warnings.push(`${label}.pixelOffset: unsupported pixelOffset (expected [x, y]), ignored`);
  return undefined;
}

/**
 * CZML origin enums use Cesium's numbering: `HorizontalOrigin`
 * LEFT=0 / CENTER=1 / RIGHT=2 and `VerticalOrigin`
 * CENTER=0 / BOTTOM=1 / BASELINE=2 / TOP=3.
 * The engine's `HorizontalOrigin` keeps Cesium's order, but its
 * `VerticalOrigin` is BASELINE=0 / BOTTOM=1 / CENTER=2 / TOP=3, so vertical
 * values must be mapped explicitly (a cast would swap CENTER with BASELINE).
 */
const CZML_VERTICAL_ORIGIN: readonly (VerticalOrigin | undefined)[] = [
  VerticalOrigin.CENTER,
  VerticalOrigin.BOTTOM,
  VerticalOrigin.BASELINE,
  VerticalOrigin.TOP,
];

/** Parse a CZML `horizontalOrigin` (Cesium 0..2, identical to the engine enum). */
function parseHorizontalOrigin(raw: unknown, warnings: string[], label: string): HorizontalOrigin | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (isFiniteNumber(raw) && Number.isInteger(raw) && raw >= 0 && raw <= 2) return raw as HorizontalOrigin;
  warnings.push(`${label}: invalid horizontalOrigin value (expected 0..2), ignored`);
  return undefined;
}

/** Parse a CZML `verticalOrigin` (Cesium 0..3) into the engine's `VerticalOrigin`. */
function parseVerticalOrigin(raw: unknown, warnings: string[], label: string): VerticalOrigin | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (isFiniteNumber(raw) && Number.isInteger(raw) && raw >= 0 && raw <= 3) {
    return CZML_VERTICAL_ORIGIN[raw];
  }
  warnings.push(`${label}: invalid verticalOrigin value (expected 0..3), ignored`);
  return undefined;
}

/** Build {@link PointGraphics} from a CZML `point` object. */
function buildPointGraphics(
  raw: unknown,
  warnings: string[],
  label: string
): PointGraphics | undefined {
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (isGraphicHidden(raw, warnings, label)) return undefined;
  const out: PointGraphics = {};
  const color = parseCzmlColor(raw.color, warnings, `${label}.color`);
  if (color) out.color = color;
  const pixelSize = parseNumber(raw.pixelSize, warnings, `${label}.pixelSize`);
  if (pixelSize !== undefined) out.pixelSize = pixelSize;
  const horizontal = parseHorizontalOrigin(raw.horizontalOrigin, warnings, `${label}.horizontalOrigin`);
  if (horizontal !== undefined) out.horizontalOrigin = horizontal;
  const vertical = parseVerticalOrigin(raw.verticalOrigin, warnings, `${label}.verticalOrigin`);
  if (vertical !== undefined) out.verticalOrigin = vertical;
  const pixelOffset = parsePixelOffset(raw.pixelOffset, warnings, label);
  if (pixelOffset) out.pixelOffset = pixelOffset;
  const ddc = parseDisplayCondition(raw.distanceDisplayCondition, warnings, label);
  if (ddc) out.distanceDisplayCondition = ddc;
  const disableDepth = parseNumber(raw.disableDepthTestDistance, warnings, `${label}.disableDepthTestDistance`);
  if (disableDepth !== undefined) out.disableDepthTestDistance = disableDepth;
  warnUnknownFields(
    raw,
    ['color', 'pixelSize', 'horizontalOrigin', 'verticalOrigin', 'pixelOffset', 'distanceDisplayCondition', 'disableDepthTestDistance', 'show'],
    warnings,
    label
  );
  // point 对象存在即视为有该 graphics（空对象 = 全缺省；非法字段已被忽略并告警，不能悄悄丢实体）
  return out;
}

/** Build {@link BillboardGraphics} from a CZML `billboard` object. */
function buildBillboardGraphics(
  raw: unknown,
  warnings: string[],
  label: string
): BillboardGraphics | undefined {
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (isGraphicHidden(raw, warnings, label)) return undefined;
  const image =
    typeof raw.image === 'string'
      ? raw.image
      : isObject(raw.image) && typeof raw.image.uri === 'string'
        ? raw.image.uri
        : undefined;
  if (image === undefined) {
    warnings.push(`${label}.image: expected a URI string, billboard ignored`);
    return undefined;
  }
  const out: BillboardGraphics = { image };
  const scale = parseNumber(raw.scale, warnings, `${label}.scale`);
  if (scale !== undefined) out.scale = scale;
  const width = parseNumber(raw.width, warnings, `${label}.width`);
  if (width !== undefined) out.width = width;
  const height = parseNumber(raw.height, warnings, `${label}.height`);
  if (height !== undefined) out.height = height;
  const color = parseCzmlColor(raw.color, warnings, `${label}.color`);
  if (color) out.color = color;
  const horizontal = parseHorizontalOrigin(raw.horizontalOrigin, warnings, `${label}.horizontalOrigin`);
  if (horizontal !== undefined) out.horizontalOrigin = horizontal;
  const vertical = parseVerticalOrigin(raw.verticalOrigin, warnings, `${label}.verticalOrigin`);
  if (vertical !== undefined) out.verticalOrigin = vertical;
  const pixelOffset = parsePixelOffset(raw.pixelOffset, warnings, label);
  if (pixelOffset) out.pixelOffset = pixelOffset;
  const ddc = parseDisplayCondition(raw.distanceDisplayCondition, warnings, label);
  if (ddc) out.distanceDisplayCondition = ddc;
  const disableDepth = parseNumber(raw.disableDepthTestDistance, warnings, `${label}.disableDepthTestDistance`);
  if (disableDepth !== undefined) out.disableDepthTestDistance = disableDepth;
  warnUnknownFields(
    raw,
    ['image', 'scale', 'width', 'height', 'color', 'horizontalOrigin', 'verticalOrigin', 'pixelOffset', 'distanceDisplayCondition', 'disableDepthTestDistance', 'show'],
    warnings,
    label
  );
  return out;
}

/** Build {@link LabelGraphics} from a CZML `label` object (font defaults to `'30px sans-serif'`). */
function buildLabelGraphics(
  raw: unknown,
  warnings: string[],
  label: string
): LabelGraphics | undefined {
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (isGraphicHidden(raw, warnings, label)) return undefined;
  let text: string | undefined;
  if (typeof raw.text === 'string') {
    text = raw.text;
  } else if (isObject(raw.text) && typeof raw.text.string === 'string') {
    text = raw.text.string;
  }
  if (text === undefined) {
    warnings.push(`${label}.text: expected a constant string, label ignored`);
    return undefined;
  }
  const out: LabelGraphics = {
    text,
    font: typeof raw.font === 'string' ? raw.font : '30px sans-serif',
  };
  const fillColor = parseCzmlColor(raw.fillColor, warnings, `${label}.fillColor`);
  if (fillColor) out.fillColor = fillColor;
  const outlineColor = parseCzmlColor(raw.outlineColor, warnings, `${label}.outlineColor`);
  if (outlineColor) out.outlineColor = outlineColor;
  const outlineWidth = parseNumber(raw.outlineWidth, warnings, `${label}.outlineWidth`);
  if (outlineWidth !== undefined) out.outlineWidth = outlineWidth;
  if (raw.style !== undefined) {
    if (isFiniteNumber(raw.style) && Number.isInteger(raw.style) && raw.style >= 0 && raw.style <= 2) {
      out.style = raw.style as LabelStyle;
    } else {
      warnings.push(`${label}.style: invalid style value (expected 0..2), ignored`);
    }
  }
  const horizontal = parseHorizontalOrigin(raw.horizontalOrigin, warnings, `${label}.horizontalOrigin`);
  if (horizontal !== undefined) out.horizontalOrigin = horizontal;
  const vertical = parseVerticalOrigin(raw.verticalOrigin, warnings, `${label}.verticalOrigin`);
  if (vertical !== undefined) out.verticalOrigin = vertical;
  const pixelOffset = parsePixelOffset(raw.pixelOffset, warnings, label);
  if (pixelOffset) out.pixelOffset = pixelOffset;
  const ddc = parseDisplayCondition(raw.distanceDisplayCondition, warnings, label);
  if (ddc) out.distanceDisplayCondition = ddc;
  const disableDepth = parseNumber(raw.disableDepthTestDistance, warnings, `${label}.disableDepthTestDistance`);
  if (disableDepth !== undefined) out.disableDepthTestDistance = disableDepth;
  warnUnknownFields(
    raw,
    ['text', 'font', 'fillColor', 'outlineColor', 'outlineWidth', 'style', 'horizontalOrigin', 'verticalOrigin', 'pixelOffset', 'distanceDisplayCondition', 'disableDepthTestDistance', 'show'],
    warnings,
    label
  );
  return out;
}

/**
 * Parse constant polyline/polygon positions (flat coordinate array). Sampled
 * positions (`epoch`) are unsupported for polylines and polygons.
 */
function buildConstantPositions(
  raw: unknown,
  warnings: string[],
  label: string
): Cartesian3[] | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (raw.epoch !== undefined) {
    warnings.push(`${label}: unsupported sampled positions (epoch), ignored`);
    return undefined;
  }
  const kinds = (['cartographicDegrees', 'cartographic', 'cartesian'] as const).filter(
    (kind) => kind in raw
  );
  if (kinds.length === 0) {
    warnings.push(`${label}: no supported coordinates (cartographicDegrees / cartographic / cartesian), ignored`);
    return undefined;
  }
  const kind = kinds[0];
  const radians = kind === 'cartographic';
  const values = toNumberArray(raw[kind], warnings, `${label}.${kind}`);
  if (!values || values.length === 0) return undefined;
  // cartographicDegrees / cartographic: 3 components per vertex (height) or 2 (lon/lat only);
  // cartesian: always 3. When divisible by both (e.g. 6/12 values) the 3-component form wins.
  let stride = 3;
  if (kind !== 'cartesian' && values.length % 3 !== 0) {
    if (values.length % 2 === 0) {
      stride = 2;
    } else {
      warnings.push(`${label}.${kind}: length ${values.length} is not a multiple of 2 or 3, ignored`);
      return undefined;
    }
  }
  if (kind === 'cartesian' && values.length % 3 !== 0) {
    warnings.push(`${label}.${kind}: length ${values.length} is not a multiple of 3, ignored`);
    return undefined;
  }
  const count = Math.floor(values.length / stride);
  const positions: Cartesian3[] = [];
  for (let i = 0; i < count; i++) {
    const offset = i * stride;
    if (kind === 'cartesian') {
      positions.push(
        ecefMetresToNormalized(values[offset], values[offset + 1], values[offset + 2])
      );
    } else {
      const lonLat = toLonLatDegrees(
        stride === 3 ? values.slice(offset, offset + 3) : [values[offset], values[offset + 1], 0],
        radians
      );
      positions.push(lonLatToNormalized(lonLat[0], lonLat[1], lonLat[2]));
    }
  }
  return positions;
}

/** Build {@link PolylineGraphics} from a CZML `polyline` object (solidColor material only). */
function buildPolylineGraphics(
  raw: unknown,
  warnings: string[],
  label: string
): PolylineGraphics | undefined {
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (isGraphicHidden(raw, warnings, label)) return undefined;
  const positions = buildConstantPositions(raw.positions, warnings, `${label}.positions`);
  if (!positions || positions.length < 2) {
    warnings.push(`${label}: polyline requires constant positions (>= 2 vertices), polyline ignored`);
    return undefined;
  }
  const out: PolylineGraphics = {
    positions,
    color: parseMaterialColor(raw.material, warnings, label, Color.WHITE),
  };
  const width = parseNumber(raw.width, warnings, `${label}.width`);
  if (width !== undefined) out.width = width;
  if (raw.clampToGround === true) {
    out.heightReference = 'clampToGround';
  } else if (raw.clampToGround !== undefined && raw.clampToGround !== false) {
    warnings.push(`${label}.clampToGround: expected a boolean, ignored`);
  }
  const ddc = parseDisplayCondition(raw.distanceDisplayCondition, warnings, label);
  if (ddc) out.distanceDisplayCondition = ddc;
  warnUnknownFields(raw, ['positions', 'material', 'width', 'clampToGround', 'distanceDisplayCondition', 'show'], warnings, label);
  return out;
}

/** Build {@link PolygonGraphics} from a CZML `polygon` object (positions / holes / height). */
function buildPolygonGraphics(
  raw: unknown,
  warnings: string[],
  label: string
): PolygonGraphics | undefined {
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (isGraphicHidden(raw, warnings, label)) return undefined;
  const positions = buildConstantPositions(raw.positions, warnings, `${label}.positions`);
  if (!positions || positions.length < 3) {
    warnings.push(`${label}: polygon requires constant positions (>= 3 vertices), polygon ignored`);
    return undefined;
  }
  const hierarchy: PolygonHierarchy = { positions };
  if (raw.holes !== undefined) {
    if (Array.isArray(raw.holes)) {
      const holes: Cartesian3[][] = [];
      raw.holes.forEach((hole, index) => {
        const holePositions = buildConstantPositions(hole, warnings, `${label}.holes[${index}]`);
        if (holePositions && holePositions.length >= 3) holes.push(holePositions);
      });
      if (holes.length > 0) hierarchy.holes = holes;
    } else {
      warnings.push(`${label}.holes: expected an array, ignored`);
    }
  }
  const out: PolygonGraphics = {
    hierarchy,
    color: parseMaterialColor(raw.material, warnings, label, Color.WHITE),
  };
  if (raw.perPositionHeight === true) {
    out.perPositionHeight = true;
  } else if (raw.perPositionHeight !== undefined && raw.perPositionHeight !== false) {
    warnings.push(`${label}.perPositionHeight: expected a boolean, ignored`);
  }
  const height = parseNumber(raw.height, warnings, `${label}.height`);
  if (height !== undefined) {
    // metres -> normalised units (1.0 = EARTH_SCALE metres), matching polygon.height semantics.
    out.height = height / Cartesian3.EARTH_RADIUS;
  }
  if (raw.extrudedHeight !== undefined) {
    warnings.push(`${label}: unsupported CZML field 'extrudedHeight', ignored`);
  }
  if (raw.fill === false) {
    warnings.push(`${label}.fill: outline-only polygons are unsupported, fill drawn anyway`);
  }
  warnUnknownFields(
    raw,
    ['positions', 'holes', 'material', 'height', 'perPositionHeight', 'extrudedHeight', 'fill', 'show'],
    warnings,
    label
  );
  return out;
}

/** Build {@link ModelGraphics} from a CZML `model` object (`gltf` URI, scale, minimumPixelSize). */
function buildModelGraphics(
  raw: unknown,
  warnings: string[],
  label: string
): ModelGraphics | undefined {
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (isGraphicHidden(raw, warnings, label)) return undefined;
  const uri =
    typeof raw.gltf === 'string' ? raw.gltf : typeof raw.uri === 'string' ? raw.uri : undefined;
  if (uri === undefined) {
    warnings.push(`${label}.gltf: expected a URI string, model ignored`);
    return undefined;
  }
  const out: ModelGraphics = { uri };
  const scale = parseNumber(raw.scale, warnings, `${label}.scale`);
  if (scale !== undefined) {
    // CZML scale multiplies metres; the engine model scale is expressed in
    // normalised ECEF units (1 unit = EARTH_SCALE metres).
    out.scale = scale / Cartesian3.EARTH_RADIUS;
  }
  const minimumPixelSize = parseNumber(raw.minimumPixelSize, warnings, `${label}.minimumPixelSize`);
  if (minimumPixelSize !== undefined) out.minimumPixelSize = minimumPixelSize;
  warnUnknownFields(raw, ['gltf', 'uri', 'scale', 'minimumPixelSize', 'show'], warnings, label);
  return out;
}

/** Build {@link CylinderGraphics} from a CZML `cylinder` object. */
function buildCylinderGraphics(
  raw: unknown,
  warnings: string[],
  label: string
): CylinderGraphics | undefined {
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (isGraphicHidden(raw, warnings, label)) return undefined;
  const length = parseNumber(raw.length, warnings, `${label}.length`);
  if (length === undefined) {
    warnings.push(`${label}.length: missing, using default 1`);
  }
  const topRadius = parseNumber(raw.topRadius, warnings, `${label}.topRadius`);
  if (topRadius === undefined) {
    warnings.push(`${label}.topRadius: missing, using default 0`);
  }
  const bottomRadius = parseNumber(raw.bottomRadius, warnings, `${label}.bottomRadius`);
  if (bottomRadius === undefined) {
    warnings.push(`${label}.bottomRadius: missing, using default 1`);
  }
  const out: CylinderGraphics = {
    length: length ?? 1,
    topRadius: topRadius ?? 0,
    bottomRadius: bottomRadius ?? 1,
  };
  if (raw.material !== undefined) {
    out.color = parseMaterialColor(raw.material, warnings, label, Color.WHITE);
  }
  warnUnknownFields(raw, ['length', 'topRadius', 'bottomRadius', 'material', 'show'], warnings, label);
  return out;
}

/** Build {@link PathGraphics} from a CZML `path` object. */
function buildPathGraphics(
  raw: unknown,
  warnings: string[],
  label: string
): PathGraphics | undefined {
  if (!isObject(raw)) {
    warnings.push(`${label}: expected an object, ignored`);
    return undefined;
  }
  if (isGraphicHidden(raw, warnings, label)) return undefined;
  const out: PathGraphics = {};
  const leadTime = parseNumber(raw.leadTime, warnings, `${label}.leadTime`);
  if (leadTime !== undefined) out.leadTime = leadTime;
  const trailTime = parseNumber(raw.trailTime, warnings, `${label}.trailTime`);
  if (trailTime !== undefined) out.trailTime = trailTime;
  const width = parseNumber(raw.width, warnings, `${label}.width`);
  if (width !== undefined) out.width = width;
  const resolution = parseNumber(raw.resolution, warnings, `${label}.resolution`);
  if (resolution !== undefined) out.resolution = resolution;
  if (raw.material !== undefined) {
    out.color = parseMaterialColor(raw.material, warnings, label, Color.WHITE);
  }
  const ddc = parseDisplayCondition(raw.distanceDisplayCondition, warnings, label);
  if (ddc) out.distanceDisplayCondition = ddc;
  warnUnknownFields(
    raw,
    ['leadTime', 'trailTime', 'width', 'resolution', 'material', 'distanceDisplayCondition', 'show'],
    warnings,
    label
  );
  return Object.keys(out).length > 0 ? out : undefined;
}

/** Parse the `document` packet's `clock` member into {@link CzmlDataSourceClock}. */
function parseDocumentClock(raw: unknown, warnings: string[]): CzmlDataSourceClock | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (!isObject(raw)) {
    warnings.push(`document.clock: expected an object, ignored`);
    return undefined;
  }
  const clock: CzmlDataSourceClock = {};
  if (raw.interval !== undefined) {
    if (typeof raw.interval === 'string') {
      clock.interval = raw.interval;
      const parts = raw.interval.split('/');
      if (parts.length === 2) {
        const start = parseIsoDate(parts[0], warnings, 'document.clock.interval');
        const stop = parseIsoDate(parts[1], warnings, 'document.clock.interval');
        if (start && stop) {
          clock.start = start;
          clock.stop = stop;
        }
      } else {
        warnings.push(`document.clock.interval: expected 'start/stop', ignored`);
      }
    } else {
      warnings.push(`document.clock.interval: expected a string, ignored`);
    }
  }
  if (raw.currentTime !== undefined) {
    if (typeof raw.currentTime === 'string') {
      clock.currentTime = raw.currentTime;
      const current = parseIsoDate(raw.currentTime, warnings, 'document.clock.currentTime');
      if (current) clock.current = current;
    } else {
      warnings.push(`document.clock.currentTime: expected a string, ignored`);
    }
  }
  const multiplier = parseNumber(raw.multiplier, warnings, 'document.clock.multiplier');
  if (multiplier !== undefined) clock.multiplier = multiplier;
  if (raw.step !== undefined) {
    if (typeof raw.step === 'string' || isFiniteNumber(raw.step)) {
      clock.step = raw.step;
    } else {
      warnings.push(`document.clock.step: expected a string or number, ignored`);
    }
  }
  warnUnknownFields(raw, ['interval', 'currentTime', 'multiplier', 'step'], warnings, 'document.clock');
  return clock;
}

/** Build an {@link Entity} from one merged CZML packet. */
function processEntityPacket(
  packet: Record<string, unknown>,
  id: string,
  warnings: string[]
): Entity {
  const options: EntityOptions = { id };
  if (typeof packet.name === 'string') {
    options.name = packet.name;
  } else if (packet.name !== undefined) {
    warnings.push(`packet '${id}'.name: expected a string, ignored`);
  }
  for (const key of Object.keys(packet)) {
    const value = packet[key];
    switch (key) {
      case 'id':
      case 'name':
        break;
      case 'availability': {
        const availability = parseAvailability(value, warnings, `packet '${id}'.availability`);
        if (availability) options.availability = availability;
        break;
      }
      case 'show': {
        const show = parseShow(value, warnings, `packet '${id}'.show`);
        if (show !== undefined) options.show = show;
        break;
      }
      case 'position': {
        const position = buildPositionProperty(value, warnings, `packet '${id}'.position`);
        if (position !== undefined) options.position = position;
        break;
      }
      case 'orientation': {
        const orientation = buildOrientationProperty(value, warnings, `packet '${id}'.orientation`);
        if (orientation !== undefined) options.orientation = orientation;
        break;
      }
      case 'properties': {
        const props = parsePacketProperties(value, warnings, `packet '${id}'.properties`);
        if (props) options.properties = { ...(options.properties ?? {}), ...props };
        break;
      }
      case 'description': {
        if (typeof value === 'string') {
          options.properties = { ...(options.properties ?? {}), description: value };
        } else {
          warnings.push(`packet '${id}'.description: expected a string, ignored`);
        }
        break;
      }
      case 'point': {
        const graphics = buildPointGraphics(value, warnings, `packet '${id}'.point`);
        if (graphics) options.point = graphics;
        break;
      }
      case 'billboard': {
        const graphics = buildBillboardGraphics(value, warnings, `packet '${id}'.billboard`);
        if (graphics) options.billboard = graphics;
        break;
      }
      case 'label': {
        const graphics = buildLabelGraphics(value, warnings, `packet '${id}'.label`);
        if (graphics) options.label = graphics;
        break;
      }
      case 'polyline': {
        const graphics = buildPolylineGraphics(value, warnings, `packet '${id}'.polyline`);
        if (graphics) options.polyline = graphics;
        break;
      }
      case 'polygon': {
        const graphics = buildPolygonGraphics(value, warnings, `packet '${id}'.polygon`);
        if (graphics) options.polygon = graphics;
        break;
      }
      case 'model': {
        const graphics = buildModelGraphics(value, warnings, `packet '${id}'.model`);
        if (graphics) options.model = graphics;
        break;
      }
      case 'cylinder': {
        const graphics = buildCylinderGraphics(value, warnings, `packet '${id}'.cylinder`);
        if (graphics) options.cylinder = graphics;
        break;
      }
      case 'path': {
        const graphics = buildPathGraphics(value, warnings, `packet '${id}'.path`);
        if (graphics) options.path = graphics;
        break;
      }
      case 'ellipse': {
        warnings.push(`packet '${id}': unsupported CZML graphic 'ellipse', ignored`);
        break;
      }
      default:
        warnings.push(`packet '${id}': unsupported CZML field '${key}', ignored`);
    }
  }
  return new Entity(options);
}

/**
 * Pure CZML-to-entity conversion: merge packets by `id` (later packets
 * override earlier top-level keys), then create one {@link Entity} per packet
 * into `entities` (the `document` packet configures the clock / name instead).
 *
 * @param packets - raw CZML packet array (already JSON-parsed).
 * @param entities - target collection (ids come from packet `id`s; duplicates
 *   after merging are impossible).
 * @param clock - optional out/in object: when the `document` packet defines a
 *   `clock`, its fields are assigned onto this object (present document fields
 *   overwrite; absent ones keep prior values).
 * @returns the document name (when present), the clock object and all warnings.
 * @throws when a packet is not an object or lacks a string `id`.
 */
export function czmlToEntities(
  packets: unknown[],
  entities: EntityCollection,
  clock?: CzmlDataSourceClock
): CzmlParseResult {
  const warnings: string[] = [];
  const merged = new Map<string, Record<string, unknown>>();
  const order: string[] = [];
  packets.forEach((raw, index) => {
    if (!isObject(raw)) {
      throw new Error(`CzmlDataSource: packet at index ${index} is not an object`);
    }
    const id = raw.id;
    if (typeof id !== 'string' || id.length === 0) {
      throw new Error(`CzmlDataSource: packet at index ${index} is missing a string 'id'`);
    }
    const existing = merged.get(id);
    if (existing) {
      // Top-level merge: later packet keys override earlier ones (shallow).
      merged.set(id, { ...existing, ...raw });
    } else {
      merged.set(id, { ...raw });
      order.push(id);
    }
  });

  let documentName: string | undefined;
  let resultClock: CzmlDataSourceClock | undefined = clock;
  for (const id of order) {
    const packet = merged.get(id);
    if (!packet) continue;
    if (id === 'document') {
      for (const key of Object.keys(packet)) {
        if (key !== 'id' && key !== 'name' && key !== 'clock' && key !== 'version') {
          warnings.push(`document: unsupported CZML field '${key}', ignored`);
        }
      }
      if (typeof packet.name === 'string') documentName = packet.name;
      const parsedClock = parseDocumentClock(packet.clock, warnings);
      if (parsedClock) {
        if (resultClock) Object.assign(resultClock, parsedClock);
        else resultClock = parsedClock;
      }
      continue;
    }
    entities.add(processEntityPacket(packet, id, warnings));
  }
  return { name: documentName, clock: resultClock, warnings };
}

/** Parse CZML JSON text into a packet array; throws with a clear message on bad input. */
function parseJsonText(text: string, source: string): unknown[] {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    throw new Error(
      `CzmlDataSource: invalid JSON in ${source} (${error instanceof Error ? error.message : String(error)})`
    );
  }
  if (!Array.isArray(parsed)) {
    throw new Error('CzmlDataSource: CZML document must be an array of packets');
  }
  return parsed;
}

/**
 * CzmlDataSource - a loaded CZML document: {@link CzmlDataSource.entities},
 * the parsed {@link CzmlDataSource.clock} and all {@link CzmlDataSource.warnings}.
 * Shape mirrors {@link GeoJsonDataSource} (`load` / `loadString`).
 */
export class CzmlDataSource {
  /** Name of this data source (document name wins over the URL file name). */
  name: string;

  /** Entities created by {@link CzmlDataSource.load}. */
  readonly entities: EntityCollection = new EntityCollection();

  /** Parsed `document.clock` (`undefined` when the document has none). */
  clock?: CzmlDataSourceClock;

  /** Warnings for skipped / unsupported / malformed members (never thrown). */
  readonly warnings: string[] = [];

  constructor(name: string) {
    this.name = name;
  }

  /**
   * Load CZML from a URL or an already-parsed packet array.
   *
   * @param input - URL to fetch, or a CZML packet array.
   * @param options - load options (`name`, `clock`).
   * @returns a promise resolving to the populated data source.
   */
  static async load(
    input: string | object[],
    options: CzmlLoadOptions = {}
  ): Promise<CzmlDataSource> {
    let packets: unknown[];
    let defaultName = 'CZML';
    if (typeof input === 'string') {
      const response = await fetch(input);
      if (!response.ok) {
        throw new Error(
          `CzmlDataSource.load: failed to fetch '${input}' (HTTP ${response.status})`
        );
      }
      const text = await response.text();
      packets = parseJsonText(text, `'${input}'`);
      const file = input.split(/[?#]/)[0].split('/');
      defaultName = file[file.length - 1] || 'CZML';
    } else if (Array.isArray(input)) {
      packets = input;
    } else {
      throw new Error('CzmlDataSource.load: input must be a URL string or an array of CZML packets');
    }
    return CzmlDataSource.fromPackets(packets, defaultName, options);
  }

  /**
   * Load CZML from a JSON string (no fetch).
   *
   * @param text - CZML JSON text.
   * @param options - load options (`name`, `clock`).
   * @returns the populated data source.
   */
  static loadString(text: string, options: CzmlLoadOptions = {}): CzmlDataSource {
    const packets = parseJsonText(text, 'CZML string');
    return CzmlDataSource.fromPackets(packets, 'CZML', options);
  }

  private static fromPackets(
    packets: unknown[],
    fallbackName: string,
    options: CzmlLoadOptions
  ): CzmlDataSource {
    const dataSource = new CzmlDataSource(options.name ?? fallbackName);
    const result = czmlToEntities(packets, dataSource.entities, options.clock);
    if (options.name === undefined && result.name !== undefined) {
      dataSource.name = result.name;
    }
    dataSource.clock = result.clock;
    dataSource.warnings.push(...result.warnings);
    return dataSource;
  }
}

export default CzmlDataSource;
