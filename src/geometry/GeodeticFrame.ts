import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';

/**
 * Geodetic helpers shared by the extent geometries (`WallGeometry`,
 * `CorridorGeometry`): conversions between the engine's normalised ECEF
 * positions (equatorial radius = 1), geodetic lon/lat (radians), heights in
 * metres above the WGS84 ellipsoid and the geodetic surface normal.
 *
 * "Height of a position" in these helpers means the geodetic height of the
 * normalised ECEF point: `Cartesian3.fromDegrees(lon, lat, h)` divided by
 * `EARTH_SCALE` recovers exactly `h`. Note that a *unit-length* position
 * (e.g. from `GeoJsonDataSource`) sits `h ≈ +5.5 km` above the ellipsoid at
 * mid-latitudes — its height is therefore positive, matching the engine's
 * existing "unit sphere vs ellipsoid" convention.
 */

/** Equatorial radius in metres (normalised unit → metres). */
export const EARTH_SCALE = Cartographic.EARTH_SCALE;

const SEMI_MAJOR = 6378137.0;
const SEMI_MINOR = 6356752.3142;
const ECCENTRICITY_SQ = 1.0 - (SEMI_MINOR * SEMI_MINOR) / (SEMI_MAJOR * SEMI_MAJOR);

/** Geodetic coordinates of a position: radians + height in metres above the ellipsoid. */
export interface GeodeticCoordinates {
  /** Longitude in radians (−π..π). */
  longitude: number;
  /** Geodetic latitude in radians (−π/2..π/2). */
  latitude: number;
  /** Height above the WGS84 ellipsoid in metres. */
  heightM: number;
}

/**
 * Normalised ECEF position → geodetic longitude / latitude (radians) and
 * height (metres). Uses the exact ECEF inverse ({@link Cartographic.fromCartesian})
 * on the metre-scaled position.
 */
export function geodeticFromNormalized(position: Cartesian3): GeodeticCoordinates {
  const metres = new Cartesian3(
    position.x * EARTH_SCALE,
    position.y * EARTH_SCALE,
    position.z * EARTH_SCALE
  );
  const carto = Cartographic.fromCartesian(metres);
  return {
    longitude: carto.longitude,
    latitude: carto.latitude,
    heightM: carto.height * EARTH_SCALE,
  };
}

/**
 * Geodetic longitude / latitude (radians) and height (metres) → normalised
 * ECEF position on the WGS84 ellipsoid offset **along the geodetic normal**
 * (the same parametrisation as `Cartesian3.fromDegrees`, divided by
 * `EARTH_SCALE`):
 * `P(h) = ((N + h)·cosφ·cosλ, (N + h)·cosφ·sinλ, (N·(1 − e²) + h)·sinφ)`.
 */
export function normalizedFromGeodetic(
  longitude: number,
  latitude: number,
  heightM: number,
  result: Cartesian3 = new Cartesian3()
): Cartesian3 {
  const sinLat = Math.sin(latitude);
  const cosLat = Math.cos(latitude);
  const N = SEMI_MAJOR / Math.sqrt(1.0 - ECCENTRICITY_SQ * sinLat * sinLat);
  const x = (N + heightM) * cosLat * Math.cos(longitude);
  const y = (N + heightM) * cosLat * Math.sin(longitude);
  const z = (N * (1.0 - ECCENTRICITY_SQ) + heightM) * sinLat;
  result.x = x / EARTH_SCALE;
  result.y = y / EARTH_SCALE;
  result.z = z / EARTH_SCALE;
  return result;
}

/** Unit geodetic outward normal at (longitude, latitude) in radians. */
export function geodeticNormal(longitude: number, latitude: number): Cartesian3 {
  const cosLat = Math.cos(latitude);
  return new Cartesian3(cosLat * Math.cos(longitude), cosLat * Math.sin(longitude), Math.sin(latitude));
}

/** Wrap a longitude difference into (−π, π] (shortest arc). */
export function wrapLongitudeDelta(delta: number): number {
  if (delta > Math.PI) return delta - 2 * Math.PI;
  if (delta < -Math.PI) return delta + 2 * Math.PI;
  return delta;
}
