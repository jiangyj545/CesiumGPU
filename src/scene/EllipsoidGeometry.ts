import { Cartesian3 } from '../math/Cartesian3';
import { CesiumMath } from '../math/CesiumMath';

export interface EllipsoidGeometryOptions {
  /** Semi-axes in meters. Default: WGS84 */
  radii?: Cartesian3;
  /** Number of subdivisions in the longitude direction. Default: 64 */
  stackPartitions?: number;
  /** Number of subdivisions in the latitude direction. Default: 32 */
  slicePartitions?: number;
}

export interface GeometryBuffers {
  positions: Float32Array;    // vec3 per vertex
  normals: Float32Array;      // vec3 per vertex
  uvs: Float32Array;          // vec2 per vertex
  indices: Uint32Array;       // triangles
  vertexCount: number;
  indexCount: number;
}

export interface CreateRegionOptions {
  /**
   * UV sub-rect mapped over the region (u0/v0 at the northwest corner).
   * Default: the full [0, 1] range. Used to sample an ancestor tile texture
   * when a tile's own texture has not loaded yet.
   */
  uvRect?: { u0: number; v0: number; u1: number; v1: number };
  /**
   * Radial scale applied to the surface positions. Default: 1. Tile
   * primitives use a value slightly above 1 to sit just above the base
   * globe and avoid z-fighting.
   */
  radiusScale?: number;
  /**
   * Forced radial scale at the north/south edge rows, ramping linearly back
   * to `radiusScale` over `edgeLiftRamp` stacks. Coarse tiles sit on a
   * larger lift than fine ones (grazing-angle sagitta margin); without this
   * the shared latitude circle of a coarse/fine pair shows a visible radial
   * step. Matching the edge row to the neighbour's lift keeps every seam
   * pair at the same radius (seam continuity rule).
   */
  edgeLift?: { north?: number; south?: number };
  /** Stacks used to ramp from edgeLift to radiusScale. Default: 2. */
  edgeLiftRamp?: number;
  /**
   * Skirt depth as a fraction of the local radius (normalised radius units).
   * When > 0, the four edge rows/columns each get a duplicated "skirt" vertex
   * ring pushed radially inward by this fraction, with a triangle strip
   * connecting it to the surface edge — hiding the wedge-shaped T-junction
   * slivers where quadtree tiles of different levels share an edge (coarse
   * edge = chord, fine mid-edge vertices on the arc). CesiumJS skirt
   * semantics. Default: 0 (no skirt, byte-identical geometry).
   */
  skirtDepth?: number;
  /**
   * Map v through the Web-Mercator function instead of linearly. Mercator
   * tile images distribute their pixel rows uniformly in Mercator-y space,
   * which is non-linear in latitude — a linear v makes every row's content
   * sit too far north (≈7.7° at mid latitudes, worse toward the poles),
   * squeezing the whole map toward the Arctic. Latitudes beyond the Mercator
   * domain (pole-stretched tile rows) clamp to the domain edge. Default:
   * false (linear).
   */
  mercatorV?: boolean;
  /**
   * RTC 几何中心：真 WGS84 归一化 ECEF [x,y,z]（f64，通常 = tile 中心）。
   * 给出时输出顶点（含裙边）为**相对该中心的偏移**（f32 量化亚毫米），
   * 配合 Primitive.origin 走 encoded-camera 深度精确路径；缺省 undefined
   * = 绝对世界坐标（旧行为逐位兼容）。
   */
  origin?: [number, number, number];
}

/**
 * EllipsoidGeometry - Generates tessellated ellipsoid geometry (UV sphere).
 * Matches Cesium's EllipsoidGeometry API.
 */
export class EllipsoidGeometry {
  private _options: Required<EllipsoidGeometryOptions>;

  constructor(options: EllipsoidGeometryOptions = {}) {
    this._options = {
      radii: options.radii ?? new Cartesian3(6378137.0, 6378137.0, 6356752.3142),
      stackPartitions: options.stackPartitions ?? 64,
      slicePartitions: options.slicePartitions ?? 32,
    };
  }

  /**
   * Generate vertex and index buffers for the ellipsoid.
   * Returns interleaved positions, normals, uvs and triangle indices.
   */
  createGeometry(): GeometryBuffers {
    const { radii, stackPartitions, slicePartitions } = this._options;

    // Normalize radii to unit scale (renderer works in unit-sphere space).
    // The model matrix will scale to actual size.
    const rx = 1.0;
    const ry = radii.y / radii.x;
    const rz = radii.z / radii.x;

    const stacks = stackPartitions;
    const slices = slicePartitions;

    const vertexCount = (stacks + 1) * (slices + 1);
    const positions = new Float32Array(vertexCount * 3);
    const normals   = new Float32Array(vertexCount * 3);
    const uvs       = new Float32Array(vertexCount * 2);

    let vi = 0;
    let ni = 0;
    let ti = 0;

    for (let stack = 0; stack <= stacks; stack++) {
      // phi: [π/2, -π/2] (latitude from north to south)
      const phi = CesiumMath.PI_OVER_TWO - stack * Math.PI / stacks;
      const cosPhi = Math.cos(phi);
      const sinPhi = Math.sin(phi);

      for (let slice = 0; slice <= slices; slice++) {
        // theta: [0, 2π] (longitude)
        const theta = slice * CesiumMath.TWO_PI / slices;
        const cosTheta = Math.cos(theta);
        const sinTheta = Math.sin(theta);

        // Unit-sphere position (with ellipsoid scaling)
        const nx = cosPhi * cosTheta;
        const ny = cosPhi * sinTheta;
        const nz = sinPhi;

        // Ellipsoid surface normal direction (normalised for a sphere = same as position on unit sphere).
        // For an ellipsoid (x/rx)² + (y/ry)² + (z/rz)² = 1 with x = rx·nx etc.,
        // the surface gradient is ∝ (x/rx², y/ry², z/rz²) = (nx/rx, ny/ry, nz/rz).
        const nx2 = nx / rx;
        const ny2 = ny / ry;
        const nz2 = nz / rz;
        const nLen = Math.sqrt(nx2 * nx2 + ny2 * ny2 + nz2 * nz2);

        positions[vi]     = rx * nx;
        positions[vi + 1] = ry * ny;
        positions[vi + 2] = rz * nz;
        vi += 3;

        normals[ni]     = nx2 / nLen;
        normals[ni + 1] = ny2 / nLen;
        normals[ni + 2] = nz2 / nLen;
        ni += 3;

        uvs[ti]     = slice / slices;
        uvs[ti + 1] = stack / stacks;
        ti += 2;
      }
    }

    // Generate indices
    const indexCount = stacks * slices * 6;
    const indices = new Uint32Array(indexCount);
    let idx = 0;
    const stride = slices + 1;

    for (let stack = 0; stack < stacks; stack++) {
      for (let slice = 0; slice < slices; slice++) {
        const a = stack * stride + slice;
        const b = a + stride;
        const c = b + 1;
        const d = a + 1;

        // Two triangles per quad
        indices[idx++] = a;
        indices[idx++] = b;
        indices[idx++] = d;

        indices[idx++] = b;
        indices[idx++] = c;
        indices[idx++] = d;
      }
    }

    return { positions, normals, uvs, indices, vertexCount, indexCount };
  }

  /**
   * Returns interleaved vertex buffer: [position(3), normal(3), uv(2)] per vertex.
   */
  createInterleavedBuffer(): { vertices: Float32Array; indices: Uint32Array; vertexCount: number; indexCount: number } {
    const { positions, normals, uvs, indices, vertexCount, indexCount } = this.createGeometry();

    const stride = 8; // 3 + 3 + 2 floats per vertex
    const vertices = new Float32Array(vertexCount * stride);

    for (let i = 0; i < vertexCount; i++) {
      const vi = i * stride;
      vertices[vi]     = positions[i * 3];
      vertices[vi + 1] = positions[i * 3 + 1];
      vertices[vi + 2] = positions[i * 3 + 2];
      vertices[vi + 3] = normals[i * 3];
      vertices[vi + 4] = normals[i * 3 + 1];
      vertices[vi + 5] = normals[i * 3 + 2];
      vertices[vi + 6] = uvs[i * 2];
      vertices[vi + 7] = uvs[i * 2 + 1];
    }

    return { vertices, indices, vertexCount, indexCount };
  }

  /**
   * Generate interleaved geometry for a latitude/longitude sub-region of the
   * ellipsoid (used by the imagery tile system: one patch per Web Mercator
   * tile). UVs run from northwest (u0, v0) to southeast (u1, v1) of the
   * supplied `uvRect`, defaulting to the normalised [0, 1] range.
   *
   * Positions lie on the true WGS84 ellipsoid surface (h = 0) in the
   * normalised convention (equatorial radius = 1), using the geodetic
   * parameterisation N = 1 / √(1 − e²·sin²(lat)), x = N·cos(lat)·cos(lon),
   * y = N·cos(lat)·sin(lon), z = N·(1−e²)·sin(lat) — the same mapping as
   * `Cartesian3.fromDegrees` (metres) divided by the equatorial radius. This
   * is NOT the convention of {@link createGeometry}, whose UV sphere still
   * squashes the parametric y/z linearly by the WGS84 polar ratio (the
   * pre-2026-10-22 mapping). The surface point is then scaled radially
   * (towards the geocentre) by `radiusScale`, or by `edgeLift` on the pinned
   * edge rows.
   *
   * @param west       Western edge longitude (radians)
   * @param south      Southern edge latitude (radians)
   * @param east       Eastern edge longitude (radians)
   * @param north      Northern edge latitude (radians)
   * @param partitions Subdivisions per axis (8×8 is ample for a tile)
   */
  static createRegion(
    west: number,
    south: number,
    east: number,
    north: number,
    partitions: number,
    options: CreateRegionOptions = {}
  ): { vertices: Float32Array; indices: Uint32Array; vertexCount: number; indexCount: number } {
    const uvRect  = options.uvRect ?? { u0: 0, v0: 0, u1: 1, v1: 1 };
    const scale   = options.radiusScale ?? 1.0;
    const edgeLift = options.edgeLift;
    const ratio   = WGS84_POLAR_RATIO;
    const ratioSq = ratio * ratio;
    // 真椭球映射常量：与 Cartesian3.fromDegrees（米制 WGS84）÷a 逐位一致——
    // 传感器相机/城市白模/verify-depth 全在真 WGS84 约定，瓦片几何必须同系。
    // （旧压扁系 [cosφcosλ, cosφsinλ·ρ, sinφ·ρ] 在 30.5°N 比真椭球低 13.2km、
    // 偏 22.7km：掠射/斜视采集下深度通道成片读到 13km 深的"瓦片表面"，
    // 且选择中心与相机视锥错位近场全被裁——W-A 深度残差根因，2026-10-18。）
    const e2 = 1 - ratio * ratio;

    // Mercator rows: v must follow the Mercator-y of the latitude, not the
    // latitude itself (see CreateRegionOptions.mercatorV). Precompute the
    // edge ys so each stack maps lat → normalized y → v.
    //
    // Pole-stretched rows (top/bottom tile rows) carry latitudes beyond the
    // Mercator domain ±atan(sinh π) ≈ ±85.0511°, where tan() diverges —
    // clamp into the domain so the edge v spans the whole stretch (edge-row
    // imagery smeared poleward, CesiumJS semantics).
    const mercatorV  = options.mercatorV ?? false;
    const MERC_EDGE  = Math.atan(Math.sinh(Math.PI));
    const mercY = (lat: number): number =>
      Math.asinh(Math.tan(Math.min(MERC_EDGE, Math.max(-MERC_EDGE, lat))));
    const mercNorthY = mercY(north);
    const mercSouthY = mercY(south);

    const stacks = partitions; // rows: north → south
    const slices = partitions; // columns: west → east
    const ramp = Math.min(options.edgeLiftRamp ?? 2, stacks);

    // 裙边（skirtDepth > 0 时才生成）：四条边各复制一份边缘顶点（角顶点按边
    // 重复、不去重），追加在表面网格之后。
    const skirtDepth       = options.skirtDepth ?? 0;
    const hasSkirt         = skirtDepth > 0;
    const baseVertexCount  = (stacks + 1) * (slices + 1);
    const skirtVertexCount = hasSkirt ? 2 * (slices + 1) + 2 * (stacks + 1) : 0;

    const vertexCount = baseVertexCount + skirtVertexCount;
    const vertices    = new Float32Array(vertexCount * 8); // [pos(3), normal(3), uv(2)]

    let vi = 0;
    for (let stack = 0; stack <= stacks; stack++) {
      const t   = stack / stacks;
      // 边缘行直接取端点：`north + (south − north) · 1` 在浮点下未必恰等于 `south`，
      // 而相邻瓦片的北边行是精确的 `north`——公共边两侧须逐位相同（P2-21，见
      // tileSeamWatertight.spec.ts；f32 存储后本就相等，这里把保证显式化，不依赖舍入巧合）。
      const lat = stack === 0 ? north : stack === stacks ? south : north + (south - north) * t; // row 0 = north edge
      // Per-row radial scale: edge rows can be pinned to a neighbour tile's
      // lift (seam continuity), ramping back to the tile's own scale over
      // `ramp` stacks (max() so a pinned edge never drops below the own lift).
      let rowScale = scale;
      if (edgeLift !== undefined && ramp > 0) {
        if (edgeLift.north !== undefined && stack <= ramp) {
          const k = 1 - stack / ramp;
          rowScale = Math.max(scale, scale + (edgeLift.north - scale) * k);
        } else if (edgeLift.south !== undefined && stack >= stacks - ramp) {
          const k = 1 - (stacks - stack) / ramp;
          rowScale = Math.max(scale, scale + (edgeLift.south - scale) * k);
        }
      }
      let v: number;
      if (mercatorV) {
        // Normalise this row's Mercator-y into [0, 1] across the region.
        // A row clamped entirely past the domain edge degenerates to
        // mercNorthY === mercSouthY → tn pinned to 0 (pure edge smear).
        const y = mercY(lat);
        const denom = mercSouthY - mercNorthY;
        const tn = denom !== 0 ? (y - mercNorthY) / denom : 0;
        v = uvRect.v0 + (uvRect.v1 - uvRect.v0) * tn;
      } else {
        v = uvRect.v0 + (uvRect.v1 - uvRect.v0) * t;
      }
      const cosLat = Math.cos(lat);
      const sinLat = Math.sin(lat);
      // 真椭球归一化半径系数（N/a 与 N/a·(1-e²)，h=0）——与 fromDegrees ÷a 同式。
      const nLat = 1 / Math.sqrt(1 - e2 * sinLat * sinLat);
      const zn = nLat * (1 - e2);

      for (let slice = 0; slice <= slices; slice++) {
        const s   = slice / slices;
        const lon = slice === 0 ? west : slice === slices ? east : west + (east - west) * s; // 边缘列取端点，同上
        const u   = uvRect.u0 + (uvRect.u1 - uvRect.u0) * s;

        const nx = cosLat * Math.cos(lon);
        const ny = cosLat * Math.sin(lon);
        const nz = sinLat;

        // Position（真 WGS84 归一化：x=n·cosφcosλ, y=n·cosφsinλ, z=n(1-e²)sinφ；
        // rowScale 仍为向地心的径向缩放）。RTC：origin 给定时写相对中心偏移。
        if (options.origin) {
          vertices[vi++] = rowScale * nLat * nx - options.origin[0];
          vertices[vi++] = rowScale * nLat * ny - options.origin[1];
          vertices[vi++] = rowScale * zn * nz - options.origin[2];
        } else {
          vertices[vi++] = rowScale * nLat * nx;
          vertices[vi++] = rowScale * nLat * ny;
          vertices[vi++] = rowScale * zn * nz;
        }

        // Ellipsoid surface normal (same math as createGeometry).
        const ny2  = ny / ratioSq;
        const nz2  = nz / ratioSq;
        const nLen = Math.sqrt(nx * nx + ny2 * ny2 + nz2 * nz2);
        vertices[vi++] = nx / nLen;
        vertices[vi++] = ny2 / nLen;
        vertices[vi++] = nz2 / nLen;

        vertices[vi++] = u;
        vertices[vi++] = v;
      }
    }

    // 裙边三角形：每条边 (该边顶点数 - 1) 个四边形 × 2 三角形，
    // 共 2*slices + 2*stacks 个四边形。
    const skirtIndexCount = hasSkirt ? 6 * (2 * slices + 2 * stacks) : 0;
    const indexCount = stacks * slices * 6 + skirtIndexCount;
    const indices    = new Uint32Array(indexCount);
    let   idx        = 0;
    const stride     = slices + 1;

    for (let stack = 0; stack < stacks; stack++) {
      for (let slice = 0; slice < slices; slice++) {
        const a = stack * stride + slice;
        const b = a + stride;
        const c = b + 1;
        const d = a + 1;

        indices[idx++] = a;
        indices[idx++] = b;
        indices[idx++] = d;

        indices[idx++] = b;
        indices[idx++] = c;
        indices[idx++] = d;
      }
    }

    // ── 裙边：跨 level 共边 T-junction 遮盖 ────────────────────────────────────
    // 粗层瓦片边缘是弦线（平面三角形插值），细层中点顶点浮在弧上，共边处留有
    // 楔形缝、掠射角下透出背景。把每条边的顶点复制一份、半径乘 (1-skirtDepth)
    // 向地心压，与边缘顶点连成向下垂的裙边面，从外侧遮住缝隙。
    if (hasSkirt) {
      const skirtScale = 1 - skirtDepth;
      let viSkirt = baseVertexCount; // 裙边顶点追加在表面网格之后

      // 生成一条边的裙边：edge 为表面顶点索引（按遍历顺序）。winding 推导：
      // 设遍历方向单位切向 D、径向朝外 R̂、裙边落差 -h·R̂，则四边形
      // (T_a, T_b, B_a) 的面法向 = D × (-h·R̂) = -h·(D × R̂)。
      // 北缘（D=东）：法向朝北 = 朝瓦片外侧；东缘（D=南）：D×R̂ = 西 → 法向朝东 = 外侧。
      // 南/西缘该式正好朝瓦片内侧，需翻转（交换后两个索引）。
      const emitEdgeSkirt = (edge: number[], flip: boolean): void => {
        const skirts: number[] = [];
        for (const v of edge) {
          // 同 lat/lon、半径乘 (1-skirtDepth)；法线沿用表面法线、uv 沿用边缘值。
          for (let f = 0; f < 8; f++) vertices[viSkirt * 8 + f] = vertices[v * 8 + f];
          if (options.origin) {
            // RTC：相对坐标不能直接乘 skirtScale（中心偏移会一起被缩放）——
            // abs·s - c = rel·s + c·(s-1)，分量式补偿。
            const o = options.origin;
            vertices[viSkirt * 8]     = vertices[v * 8]     * skirtScale + o[0] * (skirtScale - 1);
            vertices[viSkirt * 8 + 1] = vertices[v * 8 + 1] * skirtScale + o[1] * (skirtScale - 1);
            vertices[viSkirt * 8 + 2] = vertices[v * 8 + 2] * skirtScale + o[2] * (skirtScale - 1);
          } else {
            vertices[viSkirt * 8]     *= skirtScale;
            vertices[viSkirt * 8 + 1] *= skirtScale;
            vertices[viSkirt * 8 + 2] *= skirtScale;
          }
          skirts.push(viSkirt++);
        }
        for (let i = 0; i + 1 < edge.length; i++) {
          const ta = edge[i];
          const tb = edge[i + 1];
          const ba = skirts[i];
          const bb = skirts[i + 1];
          if (!flip) {
            indices[idx++] = ta; indices[idx++] = tb; indices[idx++] = ba;
            indices[idx++] = tb; indices[idx++] = bb; indices[idx++] = ba;
          } else {
            indices[idx++] = ta; indices[idx++] = ba; indices[idx++] = tb;
            indices[idx++] = ba; indices[idx++] = bb; indices[idx++] = tb;
          }
        }
      };

      const north: number[] = [];
      const south: number[] = [];
      const west: number[]  = [];
      const east: number[]  = [];
      for (let s = 0; s <= slices; s++) {
        north.push(0 * stride + s);      // stack 0（北缘），西 → 东
        south.push(stacks * stride + s); // stack stacks（南缘），西 → 东
      }
      for (let stack = 0; stack <= stacks; stack++) {
        west.push(stack * stride + 0);      // slice 0（西缘），北 → 南
        east.push(stack * stride + slices); // slice slices（东缘），北 → 南
      }
      emitEdgeSkirt(north, false);
      emitEdgeSkirt(south, true);
      emitEdgeSkirt(west, true);
      emitEdgeSkirt(east, false);
    }

    return { vertices, indices, vertexCount, indexCount };
  }
}

/** WGS84 polar / equatorial semi-axis ratio (6356752.3142 / 6378137). */
const WGS84_POLAR_RATIO = 6356752.3142 / 6378137.0;

export default EllipsoidGeometry;
