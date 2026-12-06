import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import type { RasterGrid } from './HydroAnalysis';

/**
 * RasterGroundMesh —— 把分析栅格变成贴地面的网格数据（纯几何，不碰 GPU），供页面喂给
 * `engine.Primitive`。两种形态对应引擎的两条绘制通道：
 *
 * 1. {@link buildGroundQuadMesh}：**按类别出四边形**（每格 / 每 stride×stride 块独立 4 顶点 + 2 三角），
 *    顶点为**绝对归一化 ECEF**（不传 origin）——给透明通道 `addTransparentPrimitive` 用。
 *    【历史契约】2026-12-05 前透明管线（TransparentShader）不分派 origin RTC 标志，带原点的相对
 *    顶点会落到地心附近 → 0 像素，所以这里只出绝对顶点。2026-12-06 起 TransparentShader 已分派
 *    flag=1/2（与 GBufferShader 同构），绝对顶点照常可用（flag=0 路径逐式未变）；f32 量化 ≈ 0.4 m，
 *    贴地面靠 `liftM` + `groundDepthBias` 压过地形。需要亚米级顶点精度时改用
 *    {@link buildGroundTextureMesh} 的 RTC 网格 + `origin`。
 * 2. {@link buildGroundTextureMesh}：**角点网格 + uv**（(nx+1)×(ny+1) 共享顶点），顶点相对 RTC
 *    中心、法线取 DEM 梯度——给不透明通道 `addPrimitive` + `setTexture` 用（同 117 页林火网格），
 *    纹理每格一个纹素（uv = ix/nx、iy/ny，纹素行 j ↔ 栅格行 j，v = 0 在南边）。
 *
 * 栅格约定同 {@link HydroAnalysis}（单元格面积约定，行 0 = 南）。绕序：西南 → 东南 → 东北 → 西北
 * （ENU 下逆时针 → 法向朝上），与 `createFireMesh` / `buildViewshedMesh` 同约定。
 */

/** 顶点交错布局：[pos3, nrm3, uv2]，8 float / 顶点（`PrimitiveOptions.vertices`）。 */
export const VERTEX_STRIDE = 8;

/** {@link buildGroundQuadMesh} 结果（绝对顶点）。 */
export interface GroundQuadMesh {
  /** 交错顶点 [pos3, nrm3, uv2]，位置为绝对归一化 ECEF。 */
  vertices: Float32Array;
  indices: Uint32Array;
  quadCount: number;
}

/** {@link buildGroundQuadMesh} 选项。 */
export interface GroundQuadMeshOptions {
  /** 抬离地表的高度（米）。缺省 2。 */
  liftM?: number;
  /**
   * 聚合步长（格）：把 stride×stride 个格并成一个绘制块，块内满足条件的格数 ≥ 一半才画。
   * 缺省 1（每格一块）。大栅格用它压顶点数。
   */
  stride?: number;
}

function validateHeightAt(heightAt: unknown): asserts heightAt is (lon: number, lat: number) => number {
  if (typeof heightAt !== 'function') throw new TypeError('heightAt 必须是 (lonDeg, latDeg) => 米 的函数');
}

function validateLift(liftM: number | undefined): number {
  const lift = liftM ?? 2;
  if (!Number.isFinite(lift)) throw new RangeError(`liftM 须为有限数，收到 ${lift}`);
  return lift;
}

/**
 * 按类别出贴地四边形：`pick(value, index)` 为真的格（或聚合块）各出一个四边形，四角高程
 * `heightAt(lon, lat) + liftM`，法线径向朝上，uv 取块内归一化坐标。
 */
export function buildGroundQuadMesh(
  raster: ArrayLike<number>,
  grid: RasterGrid,
  pick: (value: number, index: number) => boolean,
  heightAt: (lon: number, lat: number) => number,
  options?: GroundQuadMeshOptions,
): GroundQuadMesh {
  if (!raster || !grid) throw new TypeError('buildGroundQuadMesh: raster / grid 不能为空');
  if (typeof pick !== 'function') throw new TypeError('buildGroundQuadMesh: pick 必须是函数');
  validateHeightAt(heightAt);
  const { nx, ny, bounds } = grid;
  if (!Number.isInteger(nx) || nx < 1 || !Number.isInteger(ny) || ny < 1) {
    throw new RangeError(`buildGroundQuadMesh: nx / ny 须为 ≥ 1 的整数，收到 ${nx} × ${ny}`);
  }
  const n = nx * ny;
  if (raster.length < n) throw new RangeError(`buildGroundQuadMesh: raster 至少 ${n} 个值，收到 ${raster.length}`);
  if (![bounds.west, bounds.south, bounds.east, bounds.north].every(Number.isFinite) || bounds.west >= bounds.east || bounds.south >= bounds.north) {
    throw new RangeError(`buildGroundQuadMesh: bounds 非法，收到 ${JSON.stringify(bounds)}`);
  }
  const liftM = validateLift(options?.liftM);
  const stride = options?.stride ?? 1;
  if (!Number.isInteger(stride) || stride < 1) {
    throw new RangeError(`buildGroundQuadMesh: stride 须为 ≥ 1 的整数，收到 ${stride}`);
  }
  const dLon = (bounds.east - bounds.west) / nx;
  const dLat = (bounds.north - bounds.south) / ny;
  const bxCount = Math.ceil(nx / stride);
  const byCount = Math.ceil(ny / stride);

  // 第一遍：数块
  let quadCount = 0;
  for (let by = 0; by < byCount; by++) {
    for (let bx = 0; bx < bxCount; bx++) {
      const x0 = bx * stride;
      const y0 = by * stride;
      const x1 = Math.min(nx, x0 + stride);
      const y1 = Math.min(ny, y0 + stride);
      let hit = 0;
      for (let iy = y0; iy < y1; iy++) {
        for (let ix = x0; ix < x1; ix++) {
          if (pick(raster[iy * nx + ix], iy * nx + ix)) hit++;
        }
      }
      if (hit * 2 >= (x1 - x0) * (y1 - y0)) quadCount++;
    }
  }
  const vertices = new Float32Array(new ArrayBuffer(quadCount * 4 * VERTEX_STRIDE * 4));
  const indices = new Uint32Array(new ArrayBuffer(quadCount * 6 * 4));
  if (quadCount === 0) return { vertices, indices, quadCount: 0 };

  const p: [number, number, number] = [0, 0, 0];
  let quad = 0;
  for (let by = 0; by < byCount; by++) {
    for (let bx = 0; bx < bxCount; bx++) {
      const x0 = bx * stride;
      const y0 = by * stride;
      const x1 = Math.min(nx, x0 + stride);
      const y1 = Math.min(ny, y0 + stride);
      let hit = 0;
      for (let iy = y0; iy < y1; iy++) {
        for (let ix = x0; ix < x1; ix++) {
          if (pick(raster[iy * nx + ix], iy * nx + ix)) hit++;
        }
      }
      if (hit * 2 < (x1 - x0) * (y1 - y0)) continue;
      const lon0 = bounds.west + x0 * dLon;
      const lon1 = bounds.west + x1 * dLon;
      const lat0 = bounds.south + y0 * dLat;
      const lat1 = bounds.south + y1 * dLat;
      const corners: ReadonlyArray<readonly [number, number, number, number]> = [
        [lon0, lat0, 0, 0], [lon1, lat0, 1, 0], [lon1, lat1, 1, 1], [lon0, lat1, 0, 1],
      ];
      const base = quad * 4;
      for (let v = 0; v < 4; v++) {
        const [lon, lat, u, w] = corners[v];
        const h = heightAt(lon, lat);
        if (!Number.isFinite(h)) throw new RangeError(`buildGroundQuadMesh: heightAt(${lon}, ${lat}) 返回非有限数 ${h}`);
        ecefFromLonLatHeight(lon, lat, h + liftM, p);
        const len = Math.hypot(p[0], p[1], p[2]) || 1;
        const i8 = (base + v) * VERTEX_STRIDE;
        vertices[i8] = p[0];
        vertices[i8 + 1] = p[1];
        vertices[i8 + 2] = p[2];
        vertices[i8 + 3] = p[0] / len;
        vertices[i8 + 4] = p[1] / len;
        vertices[i8 + 5] = p[2] / len;
        vertices[i8 + 6] = u;
        vertices[i8 + 7] = w;
      }
      const ii = quad * 6;
      indices[ii] = base;
      indices[ii + 1] = base + 1;
      indices[ii + 2] = base + 2;
      indices[ii + 3] = base;
      indices[ii + 4] = base + 2;
      indices[ii + 5] = base + 3;
      quad++;
    }
  }
  return { vertices, indices, quadCount };
}

/** {@link buildGroundTextureMesh} 结果（RTC 相对顶点 + uv）。 */
export interface GroundTextureMesh {
  /** RTC 中心（范围中心、高程 0 的归一化 ECEF），配合 `Primitive.origin`。 */
  origin: [number, number, number];
  /** 交错顶点 [pos3(相对 origin), nrm3, uv2]；uv.x = ix/nx、uv.y = iy/ny。 */
  vertices: Float32Array;
  indices: Uint32Array;
  /** 角点高程（米），(nx+1)×(ny+1)，行 0 = 南。 */
  heights: Float32Array;
  vertexCount: number;
  triangleCount: number;
}

/** {@link buildGroundTextureMesh} 选项。 */
export interface GroundTextureMeshOptions {
  /** 抬离地表的高度（米）。缺省 2。 */
  liftM?: number;
}

/**
 * 角点网格（(nx+1)×(ny+1) 共享顶点）+ uv，供不透明通道贴一张「每格一纹素」的纹理。
 * 法线取角点高程的中心差分梯度（局部 ENU → ECEF），绕序朝上。
 */
export function buildGroundTextureMesh(
  grid: RasterGrid,
  heightAt: (lon: number, lat: number) => number,
  options?: GroundTextureMeshOptions,
): GroundTextureMesh {
  if (!grid) throw new TypeError('buildGroundTextureMesh: grid 不能为空');
  validateHeightAt(heightAt);
  const { nx, ny, bounds, cellSizeM } = grid;
  if (!Number.isInteger(nx) || nx < 1 || !Number.isInteger(ny) || ny < 1) {
    throw new RangeError(`buildGroundTextureMesh: nx / ny 须为 ≥ 1 的整数，收到 ${nx} × ${ny}`);
  }
  if (![bounds.west, bounds.south, bounds.east, bounds.north].every(Number.isFinite) || bounds.west >= bounds.east || bounds.south >= bounds.north) {
    throw new RangeError(`buildGroundTextureMesh: bounds 非法，收到 ${JSON.stringify(bounds)}`);
  }
  if (!Number.isFinite(cellSizeM) || cellSizeM <= 0) {
    throw new RangeError(`buildGroundTextureMesh: cellSizeM 须为 > 0 的有限数，收到 ${cellSizeM}`);
  }
  const liftM = validateLift(options?.liftM);
  const cols = nx + 1;
  const rows = ny + 1;
  const dLon = (bounds.east - bounds.west) / nx;
  const dLat = (bounds.north - bounds.south) / ny;
  const origin: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight((bounds.west + bounds.east) / 2, (bounds.south + bounds.north) / 2, 0, origin);

  // 角点经纬度 / 高程
  const lons = new Float64Array(cols);
  const lats = new Float64Array(rows);
  for (let ix = 0; ix < cols; ix++) lons[ix] = bounds.west + ix * dLon;
  for (let iy = 0; iy < rows; iy++) lats[iy] = bounds.south + iy * dLat;
  const heights = new Float32Array(cols * rows);
  for (let iy = 0; iy < rows; iy++) {
    for (let ix = 0; ix < cols; ix++) {
      const h = heightAt(lons[ix], lats[iy]);
      if (!Number.isFinite(h)) throw new RangeError(`buildGroundTextureMesh: heightAt(${lons[ix]}, ${lats[iy]}) 返回非有限数 ${h}`);
      heights[iy * cols + ix] = h;
    }
  }

  const vertexCount = cols * rows;
  const vertices = new Float32Array(new ArrayBuffer(vertexCount * VERTEX_STRIDE * 4));
  const p: [number, number, number] = [0, 0, 0];
  const rad = Math.PI / 180;
  for (let iy = 0; iy < rows; iy++) {
    const lat = lats[iy];
    const phi = lat * rad;
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);
    for (let ix = 0; ix < cols; ix++) {
      const lon = lons[ix];
      const lambda = lon * rad;
      const sinL = Math.sin(lambda);
      const cosL = Math.cos(lambda);
      const c = iy * cols + ix;
      ecefFromLonLatHeight(lon, lat, heights[c] + liftM, p);
      // 高程梯度（中心差分，边界单侧）→ ENU 法线 → ECEF
      const w = heights[iy * cols + (ix > 0 ? ix - 1 : ix)];
      const e = heights[iy * cols + (ix < cols - 1 ? ix + 1 : ix)];
      const s = heights[(iy > 0 ? iy - 1 : iy) * cols + ix];
      const nn = heights[(iy < rows - 1 ? iy + 1 : iy) * cols + ix];
      const sx = (ix > 0 && ix < cols - 1 ? 2 : 1) * cellSizeM;
      const sy = (iy > 0 && iy < rows - 1 ? 2 : 1) * cellSizeM;
      const dzdx = (e - w) / sx;
      const dzdy = (nn - s) / sy;
      let ne = -dzdx;
      let nno = -dzdy;
      let nu = 1;
      const len = Math.hypot(ne, nno, nu);
      ne /= len;
      nno /= len;
      nu /= len;
      // east = (−sinλ, cosλ, 0)，north = (−sinφ cosλ, −sinφ sinλ, cosφ)，up = (cosφ cosλ, cosφ sinλ, sinφ)
      const nxE = ne * -sinL + nno * -sinPhi * cosL + nu * cosPhi * cosL;
      const nyE = ne * cosL + nno * -sinPhi * sinL + nu * cosPhi * sinL;
      const nzE = nno * cosPhi + nu * sinPhi;
      const i8 = c * VERTEX_STRIDE;
      vertices[i8] = p[0] - origin[0];
      vertices[i8 + 1] = p[1] - origin[1];
      vertices[i8 + 2] = p[2] - origin[2];
      vertices[i8 + 3] = nxE;
      vertices[i8 + 4] = nyE;
      vertices[i8 + 5] = nzE;
      vertices[i8 + 6] = ix / nx;
      vertices[i8 + 7] = iy / ny;
    }
  }

  const indices = new Uint32Array(new ArrayBuffer(nx * ny * 6 * 4));
  let ii = 0;
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const a = iy * cols + ix;
      const b = a + 1;
      const cD = a + cols;
      const d = cD + 1;
      indices[ii++] = a;
      indices[ii++] = b;
      indices[ii++] = d;
      indices[ii++] = a;
      indices[ii++] = d;
      indices[ii++] = cD;
    }
  }
  return { origin, vertices, indices, heights, vertexCount, triangleCount: nx * ny * 2 };
}
