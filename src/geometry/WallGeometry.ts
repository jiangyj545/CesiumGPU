import { Cartesian3 } from '../math/Cartesian3';
import { GeometryPipeline, type InterleavedGeometryBuffers } from './GeometryPipeline';
import {
  EARTH_SCALE,
  geodeticFromNormalized,
  geodeticNormal,
  normalizedFromGeodetic,
  wrapLongitudeDelta,
} from './GeodeticFrame';

/** Options for {@link WallGeometry.createGeometry}. */
export interface WallGeometryOptions {
  /** Wall path vertices in **normalised ECEF** (Earth equatorial radius = 1). At least 2. */
  positions: Cartesian3[];
  /**
   * Minimum (bottom) heights in metres above the WGS84 ellipsoid — a single
   * number applied to every vertex, or one entry per position. When omitted the
   * bottom follows each position's own geodetic height.
   */
  minimumHeights?: number | number[];
  /**
   * Maximum (top) heights in metres above the WGS84 ellipsoid — a single number
   * or one entry per position. When omitted the top follows each position's own
   * geodetic height.
   */
  maximumHeights?: number | number[];
  /** Connect the last position back to the first (requires ≥ 3 positions). Default `false`. */
  closed?: boolean;
  /** Subdivision step along the path in radians (default 1°). Long edges are split further. */
  granularity?: number;
  /**
   * Emit both faces (outward and inward winding with opposite normals).
   * Default `true` — the opaque G-Buffer pipeline culls back faces, and a wall
   * must be visible from both sides.
   */
  doubleSided?: boolean;
}

const DEFAULT_GRANULARITY = Math.PI / 180; // 1°
const MAX_SUBDIVISION_STEPS = 4096;

/** Resolve a scalar-or-array height option into one finite number per position. */
function resolveHeights(value: number | number[] | undefined, count: number, name: string): number[] | undefined {
  if (value === undefined) return undefined;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw new Error(`WallGeometry: ${name} must be a finite number`);
    }
    return new Array<number>(count).fill(value);
  }
  if (!Array.isArray(value)) {
    throw new Error(`WallGeometry: ${name} must be a number or an array of numbers`);
  }
  if (value.length !== count) {
    throw new Error(`WallGeometry: ${name}.length (${value.length}) must match positions.length (${count})`);
  }
  for (let i = 0; i < count; i++) {
    if (typeof value[i] !== 'number' || !Number.isFinite(value[i])) {
      throw new Error(`WallGeometry: ${name}[${i}] must be a finite number`);
    }
  }
  return value;
}

/**
 * WallGeometry - A vertical curtain along a path, spanning the height range
 * between `minimumHeights` and `maximumHeights` at every position.
 *
 * Corners are placed **along the geodetic normal** on the WGS84 ellipsoid
 * (`normalizedFromGeodetic`), so a wall between heights `h0` and `h1` has a
 * corner-to-corner distance of exactly `|h1 − h0| / EARTH_SCALE` in normalised
 * units. Long edges are subdivided every `granularity` radians (linearly in
 * geodetic lon/lat, which matches the geodesic on short edges).
 *
 * Vertex layout (`GeometryPipeline` stride 8): `[x, y, z, nx, ny, nz, u, v]`;
 * `v = 0` at the bottom, `v = 1` at the top. With `doubleSided` (default) the
 * geometry contains two vertex sets — the front face (normal `tangent × up`)
 * and the back face (opposite normal, reversed winding) — so it renders
 * under the engine's `cullMode: 'back'` opaque pipeline from either side.
 *
 * Vertex count: `2 × subPoints` (single-sided) or `4 × subPoints`
 * (double-sided); without subdivision an open wall of N positions has
 * `subPoints = N`.
 */
export class WallGeometry {
  /**
   * Build wall geometry.
   *
   * @throws when the height options are malformed (non-finite values or an
   *   array whose length differs from `positions.length`).
   */
  static createGeometry(options: WallGeometryOptions): InterleavedGeometryBuffers {
    const positions = options?.positions;
    const count = Array.isArray(positions) ? positions.length : 0;
    if (count < 2) return GeometryPipeline.emptyBuffers();
    if (options.minimumHeights === undefined && options.maximumHeights === undefined) {
      // No height range at all: both sides collapse onto the positions → nothing to draw.
      return GeometryPipeline.emptyBuffers();
    }
    const minHeights = resolveHeights(options.minimumHeights, count, 'minimumHeights');
    const maxHeights = resolveHeights(options.maximumHeights, count, 'maximumHeights');
    const closed = options.closed === true && count >= 3;
    const doubleSided = options.doubleSided !== false;
    const granularity =
      options.granularity !== undefined && Number.isFinite(options.granularity) && options.granularity > 0
        ? options.granularity
        : DEFAULT_GRANULARITY;

    // Geodetic coordinates of each input position.
    const geodetic = positions.map((p) => geodeticFromNormalized(p));
    const bottomHeights = geodetic.map((g, i) => (minHeights ? minHeights[i] : g.heightM));
    const topHeights = geodetic.map((g, i) => (maxHeights ? maxHeights[i] : g.heightM));
    for (let i = 0; i < count; i++) {
      if (topHeights[i] < bottomHeights[i]) {
        const swap = bottomHeights[i];
        bottomHeights[i] = topHeights[i];
        topHeights[i] = swap;
      }
    }

    // Subdivided path: geodetic lon/lat + interpolated bottom/top heights.
    interface SubPoint {
      longitude: number;
      latitude: number;
      bottomM: number;
      topM: number;
    }
    const sub: SubPoint[] = [];
    const segmentCount = closed ? count : count - 1;
    for (let s = 0; s < segmentCount; s++) {
      const i = s;
      const j = (s + 1) % count;
      const a = geodetic[i];
      const b = geodetic[j];
      const dLon = wrapLongitudeDelta(b.longitude - a.longitude);
      const dLat = b.latitude - a.latitude;
      // Angular separation of the two geodetic normals → subdivision count.
      const dirA = geodeticNormal(a.longitude, a.latitude);
      const dirB = geodeticNormal(b.longitude, b.latitude);
      const cosAngle = Math.max(-1, Math.min(1, Cartesian3.dot(dirA, dirB)));
      const angle = Math.acos(cosAngle);
      const steps = Math.max(1, Math.min(MAX_SUBDIVISION_STEPS, Math.ceil(angle / granularity)));
      // The next segment restarts at the same geodetic point, so the shared
      // joint is emitted only once (the last segment emits its final point).
      const lastK = s === segmentCount - 1 ? steps : steps - 1;
      for (let k = 0; k <= lastK; k++) {
        const t = k / steps;
        const lat = a.latitude + dLat * t;
        sub.push({
          longitude: a.longitude + dLon * t,
          latitude: Math.max(-Math.PI / 2, Math.min(Math.PI / 2, lat)),
          bottomM: bottomHeights[i] + (bottomHeights[j] - bottomHeights[i]) * t,
          topM: topHeights[i] + (topHeights[j] - topHeights[i]) * t,
        });
      }
    }
    const subCount = sub.length;
    if (subCount < 2) return GeometryPipeline.emptyBuffers();

    const bottoms: Cartesian3[] = new Array<Cartesian3>(subCount);
    const tops: Cartesian3[] = new Array<Cartesian3>(subCount);
    const ups: Cartesian3[] = new Array<Cartesian3>(subCount);
    const cumulativeU: number[] = new Array<number>(subCount);
    let runningMetres = 0;
    for (let k = 0; k < subCount; k++) {
      const sp = sub[k];
      bottoms[k] = normalizedFromGeodetic(sp.longitude, sp.latitude, sp.bottomM);
      tops[k] = normalizedFromGeodetic(sp.longitude, sp.latitude, sp.topM);
      ups[k] = geodeticNormal(sp.longitude, sp.latitude);
      if (k > 0) runningMetres += Cartesian3.distance(bottoms[k - 1], bottoms[k]) * EARTH_SCALE;
      cumulativeU[k] = runningMetres / 1000; // km
    }

    // Per-vertex side normal: tangent (projected into the tangent plane) × up.
    const sideNormals: Cartesian3[] = new Array<Cartesian3>(subCount);
    for (let k = 0; k < subCount; k++) {
      const prev = k === 0 ? (closed ? subCount - 2 : 0) : k - 1;
      const next = k === subCount - 1 ? (closed ? 1 : subCount - 1) : k + 1;
      const tangent = Cartesian3.subtract(bottoms[next], bottoms[prev], new Cartesian3());
      const up = ups[k];
      const along = Cartesian3.dot(tangent, up);
      tangent.x -= up.x * along;
      tangent.y -= up.y * along;
      tangent.z -= up.z * along;
      const length = Cartesian3.magnitude(tangent);
      let normal: Cartesian3;
      if (length < 1e-15) {
        normal = new Cartesian3(1, 0, 0);
      } else {
        Cartesian3.multiplyByScalar(tangent, 1 / length, tangent);
        normal = Cartesian3.cross(tangent, up, new Cartesian3());
        const nLen = Cartesian3.magnitude(normal);
        if (nLen < 1e-12) normal = new Cartesian3(1, 0, 0);
        else Cartesian3.multiplyByScalar(normal, 1 / nLen, normal);
      }
      sideNormals[k] = normal;
    }

    const vertexStride = 8;
    const floatsPerVertex = subCount * 2 * vertexStride;
    const sideFloats = doubleSided ? floatsPerVertex : 0;
    const vertices = new Float32Array(floatsPerVertex + sideFloats);
    const indices: number[] = [];

    for (let k = 0; k < subCount; k++) {
      const b = bottoms[k];
      const t = tops[k];
      const n = sideNormals[k];
      const u = cumulativeU[k];
      const bottomBase = (k * 2) * vertexStride;
      const topBase = (k * 2 + 1) * vertexStride;
      vertices[bottomBase] = b.x; vertices[bottomBase + 1] = b.y; vertices[bottomBase + 2] = b.z;
      vertices[bottomBase + 3] = n.x; vertices[bottomBase + 4] = n.y; vertices[bottomBase + 5] = n.z;
      vertices[bottomBase + 6] = u; vertices[bottomBase + 7] = 0;
      vertices[topBase] = t.x; vertices[topBase + 1] = t.y; vertices[topBase + 2] = t.z;
      vertices[topBase + 3] = n.x; vertices[topBase + 4] = n.y; vertices[topBase + 5] = n.z;
      vertices[topBase + 6] = u; vertices[topBase + 7] = 1;
    }
    // Front faces: (B_k, B_k+1, T_k+1), (B_k, T_k+1, T_k) — CCW w.r.t. +n.
    for (let k = 0; k < subCount - 1; k++) {
      const b0 = k * 2;
      const t0 = b0 + 1;
      const b1 = b0 + 2;
      const t1 = b0 + 3;
      indices.push(b0, b1, t1, b0, t1, t0);
    }

    if (doubleSided) {
      const base = subCount * 2;
      for (let k = 0; k < subCount; k++) {
        const b = bottoms[k];
        const t = tops[k];
        const n = sideNormals[k];
        const u = cumulativeU[k];
        const bottomBase = (base + k * 2) * vertexStride;
        const topBase = (base + k * 2 + 1) * vertexStride;
        vertices[bottomBase] = b.x; vertices[bottomBase + 1] = b.y; vertices[bottomBase + 2] = b.z;
        vertices[bottomBase + 3] = -n.x; vertices[bottomBase + 4] = -n.y; vertices[bottomBase + 5] = -n.z;
        vertices[bottomBase + 6] = u; vertices[bottomBase + 7] = 0;
        vertices[topBase] = t.x; vertices[topBase + 1] = t.y; vertices[topBase + 2] = t.z;
        vertices[topBase + 3] = -n.x; vertices[topBase + 4] = -n.y; vertices[topBase + 5] = -n.z;
        vertices[topBase + 6] = u; vertices[topBase + 7] = 1;
      }
      // Back faces: reversed winding so the back normal faces outward.
      for (let k = 0; k < subCount - 1; k++) {
        const b0 = base + k * 2;
        const t0 = b0 + 1;
        const b1 = b0 + 2;
        const t1 = b0 + 3;
        indices.push(b0, t1, b1, b0, t0, t1);
      }
    }

    const vertexCount = subCount * 2 * (doubleSided ? 2 : 1);
    return {
      vertices,
      indices: new Uint32Array(indices),
      vertexCount,
      indexCount: indices.length,
    };
  }
}

export default WallGeometry;
