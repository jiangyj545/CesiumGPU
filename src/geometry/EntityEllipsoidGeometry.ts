import { Cartesian3 } from '../math/Cartesian3';
import { Camera } from '../scene/Camera';
import { EllipsoidGeometry } from '../scene/EllipsoidGeometry';
import { GeometryPipeline, type InterleavedGeometryBuffers } from './GeometryPipeline';

/** Options for {@link EntityEllipsoidGeometry.createGeometry}. */
export interface EntityEllipsoidGeometryOptions {
  /** Semi-axes along the local X / Y / Z axes in metres (all > 0). */
  radii: Cartesian3;
  /** Latitude subdivisions (stacks). Default 24. */
  stackPartitions?: number;
  /** Longitude subdivisions (slices). Default 48. */
  slicePartitions?: number;
}

/**
 * EntityEllipsoidGeometry - Triaxial ellipsoid in the entity local frame
 * (X / Y / Z = local east / north / up under an identity orientation),
 * mirroring Cesium's `EllipsoidGraphics` geometry.
 *
 * Reuses {@link EllipsoidGeometry} for the tessellation (normals computed on
 * the parametric ellipsoid) and bakes the semi-axes into the vertices in
 * **normalised engine units** (metres ÷ `EARTH_SCALE`), so the primitive's
 * model matrix is the pure entity frame
 * (`composeEntityFrameMatrix(position, orientation)`). Non-uniform radii are
 * baked per axis; no model-matrix scaling is needed.
 */
export class EntityEllipsoidGeometry {
  /**
   * Build ellipsoid geometry for `options.radii` (metres). Returns empty
   * buffers when any radius is missing, non-finite or ≤ 0.
   */
  static createGeometry(options: EntityEllipsoidGeometryOptions): InterleavedGeometryBuffers {
    const radii = options?.radii;
    if (
      !radii ||
      !Number.isFinite(radii.x) || !Number.isFinite(radii.y) || !Number.isFinite(radii.z) ||
      radii.x <= 0 || radii.y <= 0 || radii.z <= 0
    ) {
      return GeometryPipeline.emptyBuffers();
    }
    const geometry = new EllipsoidGeometry({
      // EllipsoidGeometry normalises by radii.x (rx = 1), so its vertex
      // positions are (nx, radii.y / radii.x · ny, radii.z / radii.x · nz).
      radii: new Cartesian3(radii.x, radii.y, radii.z),
      stackPartitions: options.stackPartitions ?? 24,
      slicePartitions: options.slicePartitions ?? 48,
    });
    const buffers = geometry.createInterleavedBuffer();

    // Scale every axis by radii.x / EARTH_SCALE → (radii.x/E · nx,
    // radii.y/E · ny, radii.z/E · nz) in normalised units; normals are already
    // unit length on the ellipsoid and stay valid for the scaled surface.
    const scale = radii.x / Camera.EARTH_SCALE;
    const vertices = buffers.vertices;
    for (let i = 0; i < vertices.length; i += 8) {
      vertices[i] *= scale;
      vertices[i + 1] *= scale;
      vertices[i + 2] *= scale;
    }
    return buffers;
  }
}

export default EntityEllipsoidGeometry;
