import { Cartesian3 } from '../math/Cartesian3';
import { GeometryPipeline, type InterleavedGeometryBuffers } from './GeometryPipeline';
import {
  EARTH_SCALE,
  geodeticFromNormalized,
  geodeticNormal,
  normalizedFromGeodetic,
  wrapLongitudeDelta,
} from './GeodeticFrame';

/** Options for {@link CorridorGeometry.createGeometry}. */
export interface CorridorGeometryOptions {
  /** Centre line vertices in **normalised ECEF** (Earth equatorial radius = 1). At least 2. */
  positions: Cartesian3[];
  /** Full corridor width in metres (> 0). */
  width: number;
  /**
   * Constant corridor surface height in metres above the WGS84 ellipsoid.
   * When omitted, each vertex keeps (and interpolation follows) the geodetic
   * height carried by its own position.
   */
  height?: number;
  /**
   * Corner join style. W3 implements `'miter'` only (other values behave as
   * miter); miter spikes are clamped to 4× the half width.
   */
  cornerType?: 'miter';
  /** Subdivision step along the path in radians (default 1°). Long edges are split further. */
  granularity?: number;
}

const DEFAULT_GRANULARITY = Math.PI / 180; // 1°
const MAX_SUBDIVISION_STEPS = 4096;
const MIN_MITER_COS = 0.25; // clamp miter ratio at 4× half width (~151° turns)

/** Horizontal (tangent-plane) unit direction from `from` to `to` at `up`; null when degenerate. */
function horizontalDirection(from: Cartesian3, to: Cartesian3, up: Cartesian3): Cartesian3 | null {
  const d = Cartesian3.subtract(to, from, new Cartesian3());
  const along = Cartesian3.dot(d, up);
  d.x -= up.x * along;
  d.y -= up.y * along;
  d.z -= up.z * along;
  const length = Cartesian3.magnitude(d);
  if (!(length > 1e-15)) return null;
  return Cartesian3.multiplyByScalar(d, 1 / length, d);
}

/** Unit vector perpendicular to `up` and `tangent` (`up × tangent` = left of travel), or null. */
function leftOf(up: Cartesian3, tangent: Cartesian3): Cartesian3 | null {
  const left = Cartesian3.cross(up, tangent, new Cartesian3());
  const length = Cartesian3.magnitude(left);
  if (!(length > 1e-15)) return null;
  return Cartesian3.multiplyByScalar(left, 1 / length, left);
}

/** Linear interpolation of two geodetic positions (shortest longitude arc). */
function lerpGeodetic(
  lon0: number, lat0: number, lon1: number, lat1: number, t: number
): { longitude: number; latitude: number } {
  return {
    longitude: lon0 + wrapLongitudeDelta(lon1 - lon0) * t,
    latitude: Math.max(-Math.PI / 2, Math.min(Math.PI / 2, lat0 + (lat1 - lat0) * t)),
  };
}

/**
 * CorridorGeometry - A flat ribbon of constant width (metres) centred on a
 * path, laid on the WGS84 ellipsoid surface at a constant or per-position
 * height.
 *
 * Construction: at every vertex the path's horizontal direction is projected
 * into the local ENU tangent plane; the left/right edges are offset by
 * `±width / 2` along the corner bisector (**miter** join, spike-clamped), then
 * the offset points are re-projected onto the ellipsoid at the corridor's
 * height. Long edges are subdivided every `granularity` radians.
 *
 * Winding is counter-clockwise seen from above (outward = geodetic up), so
 * the ribbon renders under the engine's back-face-culled pipelines. Vertices:
 * `2 × subPoints` (`[x, y, z, nx, ny, nz, u, v]`, `u = 0` left / `1` right,
 * `v` along the path in km); triangles `2 × (subPoints − 1)`.
 *
 * Note: offsets are computed in the local tangent frame — corridors spanning
 * hundreds of kilometres bend slightly relative to a pure geodesic offset
 * (acceptable for W3; document if you need planetary-scale accuracy).
 */
export class CorridorGeometry {
  /**
   * Build corridor geometry. Returns empty buffers for degenerate input
   * (fewer than 2 distinct positions, non-finite or non-positive width).
   *
   * @throws when `height` is given and is not a finite number.
   */
  static createGeometry(options: CorridorGeometryOptions): InterleavedGeometryBuffers {
    const rawPositions = options?.positions;
    if (!Array.isArray(rawPositions) || rawPositions.length < 2) return GeometryPipeline.emptyBuffers();
    const width = options.width;
    if (typeof width !== 'number' || !Number.isFinite(width) || width <= 0) {
      return GeometryPipeline.emptyBuffers();
    }
    const fixedHeight = options.height;
    if (fixedHeight !== undefined && (typeof fixedHeight !== 'number' || !Number.isFinite(fixedHeight))) {
      throw new Error('CorridorGeometry: height must be a finite number of metres');
    }
    const halfWidth = width / 2;
    const granularity =
      options.granularity !== undefined && Number.isFinite(options.granularity) && options.granularity > 0
        ? options.granularity
        : DEFAULT_GRANULARITY;

    // Drop consecutive duplicate positions so every segment has a direction.
    const positions: Cartesian3[] = [];
    for (const p of rawPositions) {
      if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) continue;
      if (positions.length > 0 && Cartesian3.distance(positions[positions.length - 1], p) < 1e-12) continue;
      positions.push(p);
    }
    const count = positions.length;
    if (count < 2) return GeometryPipeline.emptyBuffers();

    const geodetic = positions.map((p) => geodeticFromNormalized(p));
    const heights = geodetic.map((g) => (fixedHeight !== undefined ? fixedHeight : g.heightM));
    const centre = geodetic.map((g, i) => normalizedFromGeodetic(g.longitude, g.latitude, heights[i]));
    const ups = geodetic.map((g) => geodeticNormal(g.longitude, g.latitude));

    // Direction of travel at each end of every segment (tangent plane of that end).
    const segStart: (Cartesian3 | null)[] = [];
    const segEnd: (Cartesian3 | null)[] = [];
    for (let i = 0; i < count - 1; i++) {
      let start = horizontalDirection(centre[i], centre[i + 1], ups[i]);
      let end = horizontalDirection(centre[i], centre[i + 1], ups[i + 1]);
      if (!start) {
        // Degenerate horizontal projection (e.g. pure-radial points): use the chord.
        const chord = Cartesian3.subtract(centre[i + 1], centre[i], new Cartesian3());
        const len = Cartesian3.magnitude(chord);
        start = len > 0 ? Cartesian3.multiplyByScalar(chord, 1 / len, chord) : new Cartesian3(0, 0, 1);
      }
      if (!end) {
        const chord = Cartesian3.subtract(centre[i + 1], centre[i], new Cartesian3());
        const len = Cartesian3.magnitude(chord);
        end = len > 0 ? Cartesian3.multiplyByScalar(chord, 1 / len, chord) : new Cartesian3(0, 0, 1);
      }
      segStart.push(start);
      segEnd.push(end);
    }

    // Per-vertex left / right edge points (miter join in the tangent plane).
    const leftGeodetic: { longitude: number; latitude: number }[] = new Array(count);
    const rightGeodetic: { longitude: number; latitude: number }[] = new Array(count);
    for (let i = 0; i < count; i++) {
      const up = ups[i];
      const sOut = i < count - 1 && segStart[i] ? leftOf(up, segStart[i] as Cartesian3) : null;
      const sIn = i > 0 && segEnd[i - 1] ? leftOf(up, segEnd[i - 1] as Cartesian3) : null;
      let miterDir: Cartesian3;
      let miterDistance = halfWidth;
      if (sOut && sIn) {
        const sum = Cartesian3.add(sIn, sOut, new Cartesian3());
        const sumLength = Cartesian3.magnitude(sum);
        if (sumLength < 1e-9) {
          // 180° reversal: fall back to the outgoing segment's normal.
          miterDir = sOut;
        } else {
          miterDir = Cartesian3.multiplyByScalar(sum, 1 / sumLength, sum);
          const cosHalf = Math.max(MIN_MITER_COS, Cartesian3.dot(miterDir, sOut));
          miterDistance = halfWidth / cosHalf;
        }
      } else if (sOut) {
        miterDir = sOut;
      } else if (sIn) {
        miterDir = sIn;
      } else {
        // Isolated vertex with no horizontal direction: offset east.
        miterDir = new Cartesian3(0, 1, 0);
      }
      const offset = miterDistance / EARTH_SCALE;
      const left = Cartesian3.add(centre[i], Cartesian3.multiplyByScalar(miterDir, offset, new Cartesian3()), new Cartesian3());
      const right = Cartesian3.add(centre[i], Cartesian3.multiplyByScalar(miterDir, -offset, new Cartesian3()), new Cartesian3());
      const gl = geodeticFromNormalized(left);
      const gr = geodeticFromNormalized(right);
      leftGeodetic[i] = { longitude: gl.longitude, latitude: gl.latitude };
      rightGeodetic[i] = { longitude: gr.longitude, latitude: gr.latitude };
    }

    // Subdivide the path; emit left/right surface points of every sub-step.
    interface CorridorSubPoint {
      left: Cartesian3;
      right: Cartesian3;
      up: Cartesian3;
      v: number;
    }
    const subPoints: CorridorSubPoint[] = [];
    let cumulativeMetres = 0;
    let prevCentre: Cartesian3 | null = null;
    for (let i = 0; i < count - 1; i++) {
      const a = geodetic[i];
      const b = geodetic[i + 1];
      const dirA = ups[i];
      const dirB = ups[i + 1];
      const cosAngle = Math.max(-1, Math.min(1, Cartesian3.dot(dirA, dirB)));
      const angle = Math.acos(cosAngle);
      const steps = Math.max(1, Math.min(MAX_SUBDIVISION_STEPS, Math.ceil(angle / granularity)));
      const lastK = i === count - 2 ? steps : steps - 1;
      for (let k = 0; k <= lastK; k++) {
        const t = k / steps;
        const height = heights[i] + (heights[i + 1] - heights[i]) * t;
        const mid = lerpGeodetic(a.longitude, a.latitude, b.longitude, b.latitude, t);
        const lGeo = lerpGeodetic(
          leftGeodetic[i].longitude, leftGeodetic[i].latitude,
          leftGeodetic[i + 1].longitude, leftGeodetic[i + 1].latitude,
          t
        );
        const rGeo = lerpGeodetic(
          rightGeodetic[i].longitude, rightGeodetic[i].latitude,
          rightGeodetic[i + 1].longitude, rightGeodetic[i + 1].latitude,
          t
        );
        const left = normalizedFromGeodetic(lGeo.longitude, lGeo.latitude, height);
        const right = normalizedFromGeodetic(rGeo.longitude, rGeo.latitude, height);
        const centrePoint = normalizedFromGeodetic(mid.longitude, mid.latitude, height);
        if (prevCentre) cumulativeMetres += Cartesian3.distance(prevCentre, centrePoint) * EARTH_SCALE;
        prevCentre = centrePoint;
        subPoints.push({
          left,
          right,
          up: geodeticNormal(mid.longitude, mid.latitude),
          v: cumulativeMetres / 1000,
        });
      }
    }
    const subCount = subPoints.length;
    if (subCount < 2) return GeometryPipeline.emptyBuffers();

    const stride = 8;
    const vertices = new Float32Array(subCount * 2 * stride);
    const indices: number[] = [];
    for (let k = 0; k < subCount; k++) {
      const sp = subPoints[k];
      const leftBase = (k * 2) * stride;
      const rightBase = (k * 2 + 1) * stride;
      vertices[leftBase] = sp.left.x; vertices[leftBase + 1] = sp.left.y; vertices[leftBase + 2] = sp.left.z;
      vertices[leftBase + 3] = sp.up.x; vertices[leftBase + 4] = sp.up.y; vertices[leftBase + 5] = sp.up.z;
      vertices[leftBase + 6] = 0; vertices[leftBase + 7] = sp.v;
      vertices[rightBase] = sp.right.x; vertices[rightBase + 1] = sp.right.y; vertices[rightBase + 2] = sp.right.z;
      vertices[rightBase + 3] = sp.up.x; vertices[rightBase + 4] = sp.up.y; vertices[rightBase + 5] = sp.up.z;
      vertices[rightBase + 6] = 1; vertices[rightBase + 7] = sp.v;
    }
    // CCW from above: (L_k, R_k, R_k+1), (L_k, R_k+1, L_k+1).
    for (let k = 0; k < subCount - 1; k++) {
      const l0 = k * 2;
      const r0 = l0 + 1;
      const l1 = l0 + 2;
      const r1 = l0 + 3;
      indices.push(l0, r0, r1, l0, r1, l1);
    }

    return {
      vertices,
      indices: new Uint32Array(indices),
      vertexCount: subCount * 2,
      indexCount: indices.length,
    };
  }
}

export default CorridorGeometry;
