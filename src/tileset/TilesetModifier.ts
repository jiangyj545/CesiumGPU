import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { Color } from '../math/Color';
import type { Matrix4 } from '../math/Matrix4';
import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { Measure } from '../analysis/Measure';
import {
  pointInPolygon2D,
  distanceToPolygonEdgeMeters,
  triangulatePolygon2D,
  type LonLatCoord,
} from '../analysis/TerrainModification';
import type { TileCacheEntry } from './TilesetTileCache';
import type { Tileset3D } from './Tileset3D';

/**
 * f64 精度 4×4 列主序矩阵求逆。
 *
 * 3D Tiles 归一化世界矩阵上左 3×3 的尺度为 `1 / EARTH_SCALE ≈ 1.568e-7`，
 * 行列式量级 `~3.85e-21`（低于 `Matrix4.inverse` 的 `1e-15` 奇异阈值，直接调用会
 * 退化为单位阵）。本函数先按最大列范数归一化再求逆，保证米制↔归一化 ECEF 双向精确可逆。
 */
export function invertMatrix4Float64(values: ArrayLike<number>): Float64Array | null {
  const m0 = values[0],  m1 = values[1],  m2 = values[2],  m3 = values[3];
  const m4 = values[4],  m5 = values[5],  m6 = values[6],  m7 = values[7];
  const m8 = values[8],  m9 = values[9],  m10 = values[10], m11 = values[11];
  const m12 = values[12], m13 = values[13], m14 = values[14], m15 = values[15];

  // 常规仿射矩阵快速精确路径（3D Tiles modelMatrix 均满足底行 [0,0,0,1]）
  if (m3 === 0 && m7 === 0 && m11 === 0 && m15 === 1) {
    const s0 = Math.hypot(m0, m1, m2);
    const s1 = Math.hypot(m4, m5, m6);
    const s2 = Math.hypot(m8, m9, m10);
    const scale = Math.max(s0, s1, s2);
    if (!Number.isFinite(scale) || scale < 1e-30) return null;

    const invS = 1 / scale;
    const a00 = m0 * invS, a10 = m1 * invS, a20 = m2 * invS;
    const a01 = m4 * invS, a11 = m5 * invS, a21 = m6 * invS;
    const a02 = m8 * invS, a12 = m9 * invS, a22 = m10 * invS;

    const c00 = a11 * a22 - a12 * a21;
    const c01 = a12 * a20 - a10 * a22;
    const c02 = a10 * a21 - a11 * a20;
    const det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;

    const f = 1 / (det * scale);
    // 伴随矩阵转置 / (det * scale)，列主序写出 L^-1
    const i0 = c00 * f;
    const i1 = c01 * f;
    const i2 = c02 * f;
    const i4 = (a02 * a21 - a01 * a22) * f;
    const i5 = (a00 * a22 - a02 * a20) * f;
    const i6 = (a01 * a20 - a00 * a21) * f;
    const i8 = (a01 * a12 - a02 * a11) * f;
    const i9 = (a02 * a10 - a00 * a12) * f;
    const i10 = (a00 * a11 - a01 * a10) * f;

    const out = new Float64Array(16);
    out[0] = i0;  out[1] = i1;  out[2] = i2;  out[3] = 0;
    out[4] = i4;  out[5] = i5;  out[6] = i6;  out[7] = 0;
    out[8] = i8;  out[9] = i9;  out[10] = i10; out[11] = 0;
    out[12] = -(i0 * m12 + i4 * m13 + i8 * m14);
    out[13] = -(i1 * m12 + i5 * m13 + i9 * m14);
    out[14] = -(i2 * m12 + i6 * m13 + i10 * m14);
    out[15] = 1;
    return out;
  }

  // 通用 4×4 高斯-约当消元（列缩放预处理）
  const aug = new Float64Array(32); // 4 行 × 8 列（行主序）
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      aug[row * 8 + col] = values[col * 4 + row];
    }
    aug[col * 8 + 4 + col] = 1;
  }
  for (let p = 0; p < 4; p++) {
    let maxRow = p;
    let maxAbs = Math.abs(aug[p * 8 + p]);
    for (let r = p + 1; r < 4; r++) {
      const v = Math.abs(aug[r * 8 + p]);
      if (v > maxAbs) { maxAbs = v; maxRow = r; }
    }
    if (!Number.isFinite(maxAbs) || maxAbs < 1e-30) return null;
    if (maxRow !== p) {
      for (let c = 0; c < 8; c++) {
        const tmp = aug[p * 8 + c];
        aug[p * 8 + c] = aug[maxRow * 8 + c];
        aug[maxRow * 8 + c] = tmp;
      }
    }
    const diag = aug[p * 8 + p];
    for (let c = 0; c < 8; c++) aug[p * 8 + c] /= diag;
    for (let r = 0; r < 4; r++) {
      if (r === p) continue;
      const factor = aug[r * 8 + p];
      if (factor === 0) continue;
      for (let c = 0; c < 8; c++) aug[r * 8 + c] -= factor * aug[p * 8 + c];
    }
  }
  const out = new Float64Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] = aug[row * 8 + 4 + col];
    }
  }
  return out;
}

interface PreparedFlattenRegion {
  region: TilesetFlattenRegion;
  minLon: number;
  maxLon: number;
  minLat: number;
  maxLat: number;
}

/** 3D Tiles 多边形压平区域定义。 */
export interface TilesetFlattenRegion {
  id: string;
  polygon: LonLatCoord[];
  /** 压平后的目标高程（米）。 */
  targetHeight: number;
  /** 区域边缘平滑过渡宽度（米），0 表示硬压平。Default: 0 */
  featherMeters?: number;
  enabled?: boolean;
}

export interface FlattenApplyResult {
  positions: Float32Array;
  modifiedVertexCount: number;
  totalVertexCount: number;
}

/**
 * 3D Tiles 多边形压平器：
 * 支持凹/凸多边形区域管理、批量顶点高程压平、羽化平滑过渡及原始快照无损恢复。
 */
export class TilesetFlattenModifier {
  private readonly _regions = new Map<string, TilesetFlattenRegion>();
  private _originalSnapshot: Float32Array | null = null;

  addRegion(region: TilesetFlattenRegion): void {
    if (!region || !region.id) {
      throw new Error('TilesetFlattenModifier: region.id is required');
    }
    if (!Array.isArray(region.polygon) || region.polygon.length < 3) {
      throw new Error('TilesetFlattenModifier: polygon requires at least 3 vertices');
    }
    if (!Number.isFinite(region.targetHeight)) {
      throw new Error(`TilesetFlattenModifier: targetHeight must be finite, got ${region.targetHeight}`);
    }
    this._regions.set(region.id, {
      id: region.id,
      polygon: region.polygon.map((p) => [p[0], p[1]] as LonLatCoord),
      targetHeight: region.targetHeight,
      featherMeters: Math.max(0, region.featherMeters ?? 0),
      enabled: region.enabled ?? true,
    });
  }

  removeRegion(id: string): boolean {
    return this._regions.delete(id);
  }

  setTargetHeight(id: string, targetHeight: number): boolean {
    const r = this._regions.get(id);
    if (!r) return false;
    if (!Number.isFinite(targetHeight)) {
      throw new Error(`TilesetFlattenModifier: targetHeight must be finite, got ${targetHeight}`);
    }
    r.targetHeight = targetHeight;
    return true;
  }

  setEnabled(id: string, enabled: boolean): boolean {
    const r = this._regions.get(id);
    if (!r) return false;
    r.enabled = enabled;
    return true;
  }

  listRegions(): TilesetFlattenRegion[] {
    return Array.from(this._regions.values());
  }

  clear(): void {
    this._regions.clear();
  }

  /** 预处理所有激活压平区的经纬外包盒（含羽化余量），用于逐顶点 O(1) 粗剔除。 */
  private _prepareActiveRegions(): PreparedFlattenRegion[] {
    const out: PreparedFlattenRegion[] = [];
    for (const r of this._regions.values()) {
      if (r.enabled === false) continue;
      let minLon = Infinity, maxLon = -Infinity;
      let minLat = Infinity, maxLat = -Infinity;
      for (const [lon, lat] of r.polygon) {
        if (lon < minLon) minLon = lon;
        if (lon > maxLon) maxLon = lon;
        if (lat < minLat) minLat = lat;
        if (lat > maxLat) maxLat = lat;
      }
      const feather = r.featherMeters ?? 0;
      const padLat = feather > 0 ? (feather / 111_000) + 1e-5 : 1e-7;
      const midLatRad = ((minLat + maxLat) * 0.5) * (Math.PI / 180);
      const cosLat = Math.max(0.05, Math.cos(midLatRad));
      const padLon = feather > 0 ? (feather / (111_000 * cosLat)) + 1e-5 : 1e-7;
      out.push({
        region: r,
        minLon: minLon - padLon,
        maxLon: maxLon + padLon,
        minLat: minLat - padLat,
        maxLat: maxLat + padLat,
      });
    }
    return out;
  }

  /** 对单个大地坐标评估全部激活压平区；返回压平后高程与是否被修改。 */
  private _evaluateHeight(
    lon: number,
    lat: number,
    heightM: number,
    active: PreparedFlattenRegion[]
  ): { heightM: number; touched: boolean } {
    let h = heightM;
    let touched = false;
    for (const item of active) {
      if (lon < item.minLon || lon > item.maxLon || lat < item.minLat || lat > item.maxLat) {
        continue;
      }
      const r = item.region;
      if (pointInPolygon2D(lon, lat, r.polygon)) {
        h = r.targetHeight;
        touched = true;
      } else if (r.featherMeters && r.featherMeters > 0) {
        const d = distanceToPolygonEdgeMeters(lon, lat, r.polygon);
        if (d < r.featherMeters) {
          const t = Math.max(0, Math.min(1, d / r.featherMeters));
          const s = t * t * (3 - 2 * t);
          h = r.targetHeight + (h - r.targetHeight) * s;
          touched = true;
        }
      }
    }
    return { heightM: h, touched };
  }

  /**
   * 无快照版本：直接对传入的归一化 ECEF 顶点缓冲施加激活压平区，不读写 `_originalSnapshot`。
   * 适用于多瓦片并发 / 批量压平（避免不同瓦片顶点数相同时串用单快照）。
   */
  flattenPositions(
    positions: Float32Array,
    stride: number = 3,
    originOffset?: Cartesian3,
  ): FlattenApplyResult {
    const safeStride = Math.max(3, Math.floor(stride));
    const out: Float32Array<ArrayBuffer> = new Float32Array(positions);
    const active = this._prepareActiveRegions();
    const totalVertexCount = Math.floor(positions.length / safeStride);
    if (active.length === 0) {
      return { positions: out, modifiedVertexCount: 0, totalVertexCount };
    }

    const ox = originOffset?.x ?? 0;
    const oy = originOffset?.y ?? 0;
    const oz = originOffset?.z ?? 0;
    const tmpCart = new Cartesian3();
    const tmpGeo = new Cartographic();
    const ecefOut: [number, number, number] = [0, 0, 0];
    const RAD2DEG = 180 / Math.PI;
    let modifiedVertexCount = 0;

    for (let i = 0; i < totalVertexCount; i++) {
      const base = i * safeStride;
      const wx = positions[base] + ox;
      const wy = positions[base + 1] + oy;
      const wz = positions[base + 2] + oz;

      // 归一化 ECEF → 米制 → 大地坐标（TRUE WGS84 椭球逆解）。
      // 注意 `Cartographic.height` 为归一化单位（1 = EARTH_SCALE 米），须乘回米制。
      tmpCart.x = wx * Measure.EARTH_SCALE;
      tmpCart.y = wy * Measure.EARTH_SCALE;
      tmpCart.z = wz * Measure.EARTH_SCALE;
      const geoResult = Cartographic.fromCartesian(tmpCart, tmpGeo);
      const lon = geoResult.longitude * RAD2DEG;
      const lat = geoResult.latitude * RAD2DEG;
      const h0 = geoResult.height * Measure.EARTH_SCALE;
      const evalRes = this._evaluateHeight(lon, lat, h0, active);

      if (evalRes.touched) {
        ecefFromLonLatHeight(lon, lat, evalRes.heightM, ecefOut);
        out[base] = ecefOut[0] - ox;
        out[base + 1] = ecefOut[1] - oy;
        out[base + 2] = ecefOut[2] - oz;
        modifiedVertexCount++;
      }
    }

    return { positions: out, modifiedVertexCount, totalVertexCount };
  }

  /**
   * 对模型局部坐标（紧密 3 float/顶点，米制）经 `worldMatrix`（归一化 ECEF）施加压平，
   * 仅对命中的顶点做 f64 精确逆变换写回局部坐标；未命中顶点逐位保留原值。
   */
  flattenLocalPositions(
    localPositions: Float32Array,
    worldMatrix: Matrix4,
  ): FlattenApplyResult {
    const totalVertexCount = Math.floor(localPositions.length / 3);
    const out: Float32Array<ArrayBuffer> = new Float32Array(localPositions);
    const active = this._prepareActiveRegions();
    if (active.length === 0 || totalVertexCount === 0) {
      return { positions: out, modifiedVertexCount: 0, totalVertexCount };
    }

    const m = worldMatrix.values;
    const inv = invertMatrix4Float64(m);
    if (!inv) {
      return { positions: out, modifiedVertexCount: 0, totalVertexCount };
    }

    const isAffine = m[3] === 0 && m[7] === 0 && m[11] === 0 && m[15] === 1;
    const m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
    const m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7];
    const m8 = m[8], m9 = m[9], m10 = m[10], m11 = m[11];
    const m12 = m[12], m13 = m[13], m14 = m[14], m15 = m[15];

    const i0 = inv[0], i1 = inv[1], i2 = inv[2], i3 = inv[3];
    const i4 = inv[4], i5 = inv[5], i6 = inv[6], i7 = inv[7];
    const i8 = inv[8], i9 = inv[9], i10 = inv[10], i11 = inv[11];
    const i12 = inv[12], i13 = inv[13], i14 = inv[14], i15 = inv[15];

    const tmpCart = new Cartesian3();
    const tmpGeo = new Cartographic();
    const ecefOut: [number, number, number] = [0, 0, 0];
    const RAD2DEG = 180 / Math.PI;
    let modifiedVertexCount = 0;

    for (let i = 0; i < totalVertexCount; i++) {
      const base = i * 3;
      const lx = localPositions[base];
      const ly = localPositions[base + 1];
      const lz = localPositions[base + 2];

      let wx: number, wy: number, wz: number;
      if (isAffine) {
        wx = m0 * lx + m4 * ly + m8 * lz + m12;
        wy = m1 * lx + m5 * ly + m9 * lz + m13;
        wz = m2 * lx + m6 * ly + m10 * lz + m14;
      } else {
        const w = (m3 * lx + m7 * ly + m11 * lz + m15) || 1;
        wx = (m0 * lx + m4 * ly + m8 * lz + m12) / w;
        wy = (m1 * lx + m5 * ly + m9 * lz + m13) / w;
        wz = (m2 * lx + m6 * ly + m10 * lz + m14) / w;
      }

      tmpCart.x = wx * Measure.EARTH_SCALE;
      tmpCart.y = wy * Measure.EARTH_SCALE;
      tmpCart.z = wz * Measure.EARTH_SCALE;
      const geoResult = Cartographic.fromCartesian(tmpCart, tmpGeo);
      const lon = geoResult.longitude * RAD2DEG;
      const lat = geoResult.latitude * RAD2DEG;
      const h0 = geoResult.height * Measure.EARTH_SCALE;

      const evalRes = this._evaluateHeight(lon, lat, h0, active);
      if (evalRes.touched) {
        ecefFromLonLatHeight(lon, lat, evalRes.heightM, ecefOut);
        const nwx = ecefOut[0];
        const nwy = ecefOut[1];
        const nwz = ecefOut[2];
        if (isAffine) {
          // 先减平移再乘 L^-1：消除 ~1 量级坐标减法的大数相消误差
          const dx = nwx - m12;
          const dy = nwy - m13;
          const dz = nwz - m14;
          out[base]     = i0 * dx + i4 * dy + i8 * dz;
          out[base + 1] = i1 * dx + i5 * dy + i9 * dz;
          out[base + 2] = i2 * dx + i6 * dy + i10 * dz;
        } else {
          const nw = (i3 * nwx + i7 * nwy + i11 * nwz + i15) || 1;
          out[base]     = (i0 * nwx + i4 * nwy + i8 * nwz + i12) / nw;
          out[base + 1] = (i1 * nwx + i5 * nwy + i9 * nwz + i13) / nw;
          out[base + 2] = (i2 * nwx + i6 * nwy + i10 * nwz + i14) / nw;
        }
        modifiedVertexCount++;
      }
    }

    return { positions: out, modifiedVertexCount, totalVertexCount };
  }

  /**
   * 对归一化 ECEF 顶点缓冲施加全部激活压平区域，返回压平后新缓冲与受影响顶点数。
   * 首次调用自动缓存原始快照，后续可通过 `restore()` 逐位还原。
   */
  applyToPositions(
    positions: Float32Array,
    stride: number = 3,
    originOffset?: Cartesian3,
  ): FlattenApplyResult {
    if (!this._originalSnapshot || this._originalSnapshot.length !== positions.length) {
      this._originalSnapshot = new Float32Array(positions);
    }
    return this.flattenPositions(this._originalSnapshot, stride, originOffset);
  }

  /** 返回压平前的原始顶点副本（逐位一致）。 */
  restore(): Float32Array | null {
    return this._originalSnapshot ? new Float32Array(this._originalSnapshot) : null;
  }
}

/** 配套 WGSL 顶点压平着色器代码片段（支持最多 8 个经纬包围盒压平区）。 */
export const TILESET_FLATTEN_WGSL_SNIPPET = /* wgsl */ `
struct TilesetFlattenUniforms {
  // x=regionCount
  header: vec4<f32>,
  // 每区 2*vec4: [west, south, east, north], [targetHeightNorm, enabled, 0, 0]
  regions: array<vec4<f32>, 16>,
};

fn applyTilesetFlattenWGSL(worldPos: vec3<f32>, lonDeg: f32, latDeg: f32, u: TilesetFlattenUniforms) -> vec3<f32> {
  let count = min(8u, u32(max(0.0, u.header.x)));
  var p = worldPos;
  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let b = u.regions[i * 2u];
    let cfg = u.regions[i * 2u + 1u];
    if (cfg.y > 0.5 && lonDeg >= b.x && lonDeg <= b.z && latDeg >= b.y && latDeg <= b.w) {
      let r = length(p);
      if (r > 1e-6) {
        p = (p / r) * (1.0 + cfg.x);
      }
    }
  }
  return p;
}
`;

/** 倾斜模型单体化/分区分类体定义。 */
export interface ClassificationVolume {
  id: string;
  name: string;
  polygon: LonLatCoord[];
  minHeight: number;
  maxHeight: number;
  color: [number, number, number, number];
  properties?: Record<string, unknown>;
}

export interface ClassificationMesh {
  positions: Float32Array;
  indices: Uint32Array;
}

export type ClassificationSelectionListener = (
  selected: ClassificationVolume | null,
  hovered: ClassificationVolume | null,
) => void;

/**
 * 倾斜摄影模型单体化/分区分类高亮管理器：
 * 通过凹/凸多边形 + 高度区间对倾斜模型或白模进行空间单体拾取与高亮网格生成。
 */
export class TilesetClassificationManager {
  private readonly _volumes = new Map<string, ClassificationVolume>();
  private readonly _listeners = new Set<ClassificationSelectionListener>();
  private _selectedId: string | null = null;
  private _hoveredId: string | null = null;
  private _attachedTileset: Tileset3D | null = null;
  private _unsubscribeTileLoaded: (() => void) | null = null;
  private _lastMatchedTileKeys: string[] = [];
  private _activeHighlightVolume: ClassificationVolume | null = null;
  private readonly _highlightedKeys = new Set<string>();

  /** 最近一次单体命中 / 选中所匹配的 3D Tiles 瓦片 key 列表。 */
  get lastMatchedTileKeys(): string[] {
    return [...this._lastMatchedTileKeys];
  }

  /**
   * 绑定真实 `Tileset3D` 实例（传 `null` 解绑并还原已着色瓦片原色）。
   * 绑定后，`pickByEcef` 命中或 `select` 切换分区时，会自动把命中瓦片的
   * Primitive 设为分区颜色、未命中瓦片恢复构造时的材质原色。
   */
  attach(tileset: Tileset3D | null): void {
    if (this._attachedTileset === tileset) {
      if (tileset && (this._activeHighlightVolume ?? this.selected)) {
        this._applyHighlightToAttached(this._activeHighlightVolume ?? this.selected);
      }
      return;
    }

    // 解绑旧 tileset：恢复所有曾经染色的瓦片原色
    if (this._attachedTileset) {
      this._restoreAllHighlightedOnAttached();
      this._unsubscribeTileLoaded?.();
      this._unsubscribeTileLoaded = null;
    }

    this._attachedTileset = tileset;
    this._lastMatchedTileKeys = [];
    this._highlightedKeys.clear();

    if (tileset) {
      this._unsubscribeTileLoaded = tileset.onTileLoaded(() => {
        const active = this._activeHighlightVolume ?? this.selected;
        if (active) {
          this._applyHighlightToAttached(active);
        }
      });
      const active = this._activeHighlightVolume ?? this.selected;
      if (active) {
        this._applyHighlightToAttached(active);
      }
    }
  }

  addVolume(vol: ClassificationVolume): void {
    if (!vol || !vol.id) {
      throw new Error('TilesetClassificationManager: volume.id is required');
    }
    if (!Array.isArray(vol.polygon) || vol.polygon.length < 3) {
      throw new Error('TilesetClassificationManager: volume.polygon requires >= 3 points');
    }
    if (!Number.isFinite(vol.minHeight) || !Number.isFinite(vol.maxHeight) || vol.maxHeight <= vol.minHeight) {
      throw new Error('TilesetClassificationManager: maxHeight must be > minHeight');
    }
    this._volumes.set(vol.id, {
      ...vol,
      polygon: vol.polygon.map((p) => [p[0], p[1]] as LonLatCoord),
      color: [...vol.color] as [number, number, number, number],
      properties: vol.properties ? { ...vol.properties } : undefined,
    });
  }

  removeVolume(id: string): boolean {
    const removed = this._volumes.delete(id);
    if (removed) {
      if (this._selectedId === id) this._selectedId = null;
      if (this._hoveredId === id) this._hoveredId = null;
      if (this._activeHighlightVolume?.id === id) {
        this._activeHighlightVolume = null;
        if (this._attachedTileset) this._applyHighlightToAttached(null);
      }
      this._emit();
    }
    return removed;
  }

  listVolumes(): ClassificationVolume[] {
    return Array.from(this._volumes.values());
  }

  get selected(): ClassificationVolume | null {
    return this._selectedId ? (this._volumes.get(this._selectedId) ?? null) : null;
  }

  get hovered(): ClassificationVolume | null {
    return this._hoveredId ? (this._volumes.get(this._hoveredId) ?? null) : null;
  }

  onSelectionChange(listener: ClassificationSelectionListener): () => void {
    this._listeners.add(listener);
    return () => { this._listeners.delete(listener); };
  }

  /** 按经纬高命中测试（支持凹多边形与严格高度区间判定）。 */
  pickByLonLatHeight(lonDeg: number, latDeg: number, heightMeters: number): ClassificationVolume | null {
    if (!Number.isFinite(lonDeg) || !Number.isFinite(latDeg) || !Number.isFinite(heightMeters)) {
      return null;
    }
    for (const v of this._volumes.values()) {
      if (heightMeters < v.minHeight || heightMeters > v.maxHeight) continue;
      if (pointInPolygon2D(lonDeg, latDeg, v.polygon)) {
        return v;
      }
    }
    return null;
  }

  /**
   * 按归一化 ECEF 拾取世界坐标命中测试。
   * 若已 `attach(tileset)`，自动记录命中所在瓦片 key 到 `lastMatchedTileKeys`，
   * 并对命中瓦片着分区色、未命中瓦片恢复材质原色。
   */
  pickByEcef(ecefNormalized: Cartesian3): ClassificationVolume | null {
    const m = new Cartesian3(
      ecefNormalized.x * Measure.EARTH_SCALE,
      ecefNormalized.y * Measure.EARTH_SCALE,
      ecefNormalized.z * Measure.EARTH_SCALE,
    );
    const geo = Cartographic.fromCartesian(m);
    const RAD2DEG = 180 / Math.PI;
    const hit = this.pickByLonLatHeight(
      geo.longitude * RAD2DEG,
      geo.latitude * RAD2DEG,
      geo.height * Measure.EARTH_SCALE,
    );
    if (this._attachedTileset) {
      this._activeHighlightVolume = hit;
      this._applyHighlightToAttached(hit);
    }
    return hit;
  }

  select(id: string | null): ClassificationVolume | null {
    const next = id && this._volumes.has(id) ? id : null;
    const changed = next !== this._selectedId;
    if (changed) {
      this._selectedId = next;
    }
    const sel = this.selected;
    if (this._attachedTileset) {
      this._activeHighlightVolume = sel;
      this._applyHighlightToAttached(sel);
    }
    if (changed) {
      this._emit();
    }
    return sel;
  }

  hover(id: string | null): ClassificationVolume | null {
    const next = id && this._volumes.has(id) ? id : null;
    if (next !== this._hoveredId) {
      this._hoveredId = next;
      this._emit();
    }
    return this.hovered;
  }

  /** 把分区颜色施加到已绑定 tileset 的命中瓦片，未命中瓦片恢复材质原色。 */
  private _applyHighlightToAttached(vol: ClassificationVolume | null): void {
    const tileset = this._attachedTileset;
    if (!tileset) return;

    const matched: string[] = [];
    const nextHighlighted = new Set<string>();
    const highlightColor = vol
      ? new Color(vol.color[0], vol.color[1], vol.color[2], vol.color[3])
      : null;

    tileset.forEachCachedTile((entry) => {
      const isMatch = vol !== null && this._tileIntersectsVolume(entry, vol);
      if (isMatch && highlightColor) {
        matched.push(entry.key);
        nextHighlighted.add(entry.key);
        for (const prim of entry.primitives) {
          prim.color = new Color(
            highlightColor.red,
            highlightColor.green,
            highlightColor.blue,
            highlightColor.alpha
          );
        }
      } else if (this._highlightedKeys.has(entry.key) || entry.baseColors) {
        // 恢复构造时的材质原色（未命中瓦片还原）
        this._restoreEntryColor(entry);
      }
    });

    this._lastMatchedTileKeys = matched;
    this._highlightedKeys.clear();
    for (const k of nextHighlighted) this._highlightedKeys.add(k);
  }

  /** 还原已绑定 tileset 上全部曾经染色的瓦片原色。 */
  private _restoreAllHighlightedOnAttached(): void {
    const tileset = this._attachedTileset;
    if (!tileset) return;
    tileset.forEachCachedTile((entry) => {
      if (this._highlightedKeys.has(entry.key)) {
        this._restoreEntryColor(entry);
      }
    });
  }

  /** 把单个缓存条目的所有 Primitive 恢复为构造时的 `baseColors`（缺省回退白色）。 */
  private _restoreEntryColor(entry: TileCacheEntry): void {
    for (let i = 0; i < entry.primitives.length; i++) {
      const base = entry.baseColors?.[i];
      entry.primitives[i].color = base
        ? new Color(base[0], base[1], base[2], base[3])
        : new Color(1, 1, 1, 1);
    }
  }

  /**
   * 判定一个缓存瓦片是否与分区体相交（命中 = 该瓦片至少一个顶点落入分区多边形且高度区间内）：
   * 1) 有 `sourceVertices` → 均匀抽样真实顶点（每 Primitive ≤ 512 个）经 modelMatrix
   *    变到归一化 ECEF 后精确判定（唯一真值来源；tile 包围球仅作快速否决）；
   * 2) 无顶点快照（测试缝假 entry）→ 退化为 tile 包围球与多边形的水平圆相交判定。
   */
  private _tileIntersectsVolume(entry: TileCacheEntry, vol: ClassificationVolume): boolean {
    const RAD2DEG = 180 / Math.PI;
    const sources = entry.sourceVertices;
    const hasVertices = !!sources && sources.length > 0
      && sources.some((s) => s && s.length >= 8);

    if (hasVertices) {
      // 快速否决：tile 包围球若与分区高度区间 / 水平范围明显不相交则跳过逐顶点。
      // 包围球来自 tileset.json，对真实数据保守；但要求球心在地表附近且半径 < 10 km
      //（合成树 / 整树根的球心可能在地心或半径极大 → 不可信，不否决、直接逐顶点）。
      const sphere = entry.tile.sphere;
      const centerLen = Math.hypot(sphere.center.x, sphere.center.y, sphere.center.z);
      const rMeters = sphere.radius * Measure.EARTH_SCALE;
      const sphereTrustworthy = rMeters > 0 && rMeters < 10_000 && centerLen > 0.9 && centerLen < 1.1;
      if (sphereTrustworthy) {
        const centerM = new Cartesian3(
          sphere.center.x * Measure.EARTH_SCALE,
          sphere.center.y * Measure.EARTH_SCALE,
          sphere.center.z * Measure.EARTH_SCALE,
        );
        const geo = Cartographic.fromCartesian(centerM);
        const tileLon = geo.longitude * RAD2DEG;
        const tileLat = geo.latitude * RAD2DEG;
        const tileH = geo.height * Measure.EARTH_SCALE;
        if (tileH + rMeters < vol.minHeight || tileH - rMeters > vol.maxHeight) return false;
        if (distanceToPolygonEdgeMeters(tileLon, tileLat, vol.polygon) > rMeters) return false;
      }

      const tmpCart = new Cartesian3();
      const tmpGeo = new Cartographic();
      const maxSamplesPerPrim = 512;
      for (let pIdx = 0; pIdx < sources.length; pIdx++) {
        const src = sources[pIdx];
        const prim = entry.primitives[pIdx];
        if (!src || !prim || !prim.modelMatrix) continue;
        const vCount = Math.floor(src.length / 8);
        if (vCount === 0) continue;
        const m = prim.modelMatrix.values;
        const step = Math.max(1, Math.floor(vCount / maxSamplesPerPrim));
        for (let i = 0; i < vCount; i += step) {
          const base = i * 8;
          const lx = src[base], ly = src[base + 1], lz = src[base + 2];
          const wx = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
          const wy = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
          const wz = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
          tmpCart.x = wx * Measure.EARTH_SCALE;
          tmpCart.y = wy * Measure.EARTH_SCALE;
          tmpCart.z = wz * Measure.EARTH_SCALE;
          const vg = Cartographic.fromCartesian(tmpCart, tmpGeo);
          const vLon = vg.longitude * RAD2DEG;
          const vLat = vg.latitude * RAD2DEG;
          const vH = vg.height * Measure.EARTH_SCALE;
          if (vH >= vol.minHeight && vH <= vol.maxHeight && pointInPolygon2D(vLon, vLat, vol.polygon)) {
            return true;
          }
        }
      }
      return false;
    }

    // 无顶点快照：tile 包围球水平圆与多边形相交判定（保守，仅供无几何的桩）
    const sphere = entry.tile.sphere;
    const centerM = new Cartesian3(
      sphere.center.x * Measure.EARTH_SCALE,
      sphere.center.y * Measure.EARTH_SCALE,
      sphere.center.z * Measure.EARTH_SCALE,
    );
    const geo = Cartographic.fromCartesian(centerM);
    const tileLon = geo.longitude * RAD2DEG;
    const tileLat = geo.latitude * RAD2DEG;
    const tileH = geo.height * Measure.EARTH_SCALE;
    const rMeters = sphere.radius * Measure.EARTH_SCALE;
    if (tileH + rMeters < vol.minHeight || tileH - rMeters > vol.maxHeight) return false;
    if (pointInPolygon2D(tileLon, tileLat, vol.polygon)) return true;
    return distanceToPolygonEdgeMeters(tileLon, tileLat, vol.polygon) <= rMeters;
  }

  /** 生成单个分类体的三维棱柱边界网格（顶面+底面+侧面，归一化 ECEF）。 */
  buildVolumeGeometry(vol: ClassificationVolume): ClassificationMesh {
    const ring = vol.polygon;
    const n = ring.length;
    const tris = triangulatePolygon2D(ring);
    const positions: number[] = [];
    const indices: number[] = [];
    const out: [number, number, number] = [0, 0, 0];

    // 0..n-1: 底面顶点, n..2n-1: 顶面顶点
    for (let i = 0; i < n; i++) {
      ecefFromLonLatHeight(ring[i][0], ring[i][1], vol.minHeight, out);
      positions.push(out[0], out[1], out[2]);
    }
    for (let i = 0; i < n; i++) {
      ecefFromLonLatHeight(ring[i][0], ring[i][1], vol.maxHeight, out);
      positions.push(out[0], out[1], out[2]);
    }

    // 顶面与底面
    for (let i = 0; i < tris.length; i += 3) {
      indices.push(n + tris[i], n + tris[i + 1], n + tris[i + 2]);
      indices.push(tris[i], tris[i + 2], tris[i + 1]);
    }
    // 侧面
    for (let i = 0; i < n; i++) {
      const next = (i + 1) % n;
      const b0 = i;
      const b1 = next;
      const t0 = n + i;
      const t1 = n + next;
      indices.push(b0, b1, t1, b0, t1, t0);
    }

    return {
      positions: new Float32Array(positions),
      indices: new Uint32Array(indices),
    };
  }

  private _emit(): void {
    const sel = this.selected;
    const hov = this.hovered;
    for (const fn of this._listeners) fn(sel, hov);
  }
}
