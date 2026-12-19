import { Cartesian3 } from '../math/Cartesian3';
import { Camera } from '../scene/Camera';
import { GeometryPipeline, type InterleavedGeometryBuffers } from './GeometryPipeline';

/** Options for {@link BoxGeometry.createGeometry}. */
export interface BoxGeometryOptions {
  /** Full extents along the local X / Y / Z axes in metres (all > 0). */
  dimensions: Cartesian3;
}

/**
 * BoxGeometry - An axis-aligned box centred on the local origin of the entity
 * frame (X / Y / Z = local east / north / up under an identity orientation).
 *
 * Dimensions are given in **metres** and baked into the vertices in
 * normalised engine units (÷ `EARTH_SCALE`), so the primitive's model matrix
 * is the pure entity frame (`composeEntityFrameMatrix(position, orientation)`).
 * 24 vertices (4 per face, flat face normals) and 12 triangles, CCW from the
 * outside, stride 8 (`GeometryPipeline`). Empty buffers for degenerate
 * dimensions.
 */
export class BoxGeometry {
  private static readonly FACES: ReadonlyArray<{
    normal: readonly [number, number, number];
    /** Corner sign triples in CCW order seen from outside the face. */
    corners: ReadonlyArray<readonly [number, number, number]>;
  }> = [
    {
      normal: [1, 0, 0],
      corners: [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]],
    },
    {
      normal: [-1, 0, 0],
      corners: [[-1, 1, -1], [-1, -1, -1], [-1, -1, 1], [-1, 1, 1]],
    },
    {
      normal: [0, 1, 0],
      corners: [[1, 1, -1], [-1, 1, -1], [-1, 1, 1], [1, 1, 1]],
    },
    {
      normal: [0, -1, 0],
      corners: [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]],
    },
    {
      normal: [0, 0, 1],
      corners: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
    },
    {
      normal: [0, 0, -1],
      corners: [[-1, 1, -1], [1, 1, -1], [1, -1, -1], [-1, -1, -1]],
    },
  ];

  /**
   * Build box geometry for `options.dimensions` (metres). Returns empty
   * buffers when any dimension is missing, non-finite or ≤ 0.
   */
  static createGeometry(options: BoxGeometryOptions): InterleavedGeometryBuffers {
    const dims = options?.dimensions;
    if (
      !dims ||
      !Number.isFinite(dims.x) || !Number.isFinite(dims.y) || !Number.isFinite(dims.z) ||
      dims.x <= 0 || dims.y <= 0 || dims.z <= 0
    ) {
      return GeometryPipeline.emptyBuffers();
    }
    const hx = dims.x / 2 / Camera.EARTH_SCALE;
    const hy = dims.y / 2 / Camera.EARTH_SCALE;
    const hz = dims.z / 2 / Camera.EARTH_SCALE;

    const positions: number[] = [];
    const normals: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    let vertexIndex = 0;

    for (const face of BoxGeometry.FACES) {
      const [nx, ny, nz] = face.normal;
      // UV axes: pick the two in-plane axes (u = first, v = second).
      const uAxis = nx !== 0 ? [0, 1, 0] : [1, 0, 0];
      const vAxis = nz !== 0 ? [0, 1, 0] : [0, 0, 1];
      const base = vertexIndex;
      for (const [sx, sy, sz] of face.corners) {
        positions.push(sx * hx, sy * hy, sz * hz);
        normals.push(nx, ny, nz);
        const u = (sx * uAxis[0] + sy * uAxis[1] + sz * uAxis[2]) * 0.5 + 0.5;
        const v = (sx * vAxis[0] + sy * vAxis[1] + sz * vAxis[2]) * 0.5 + 0.5;
        uvs.push(u, v);
        vertexIndex++;
      }
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }

    return {
      vertices: GeometryPipeline.interleave(
        new Float32Array(positions),
        new Float32Array(normals),
        new Float32Array(uvs)
      ),
      indices: new Uint32Array(indices),
      vertexCount: vertexIndex,
      indexCount: indices.length,
    };
  }
}

export default BoxGeometry;
