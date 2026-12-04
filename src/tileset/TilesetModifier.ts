import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { Measure } from '../analysis/Measure';
import {
  pointInPolygon2D,
  distanceToPolygonEdgeMeters,
  triangulatePolygon2D,
  type LonLatCoord,
} from '../analysis/TerrainModification';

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

  /**
   * 对归一化 ECEF 顶点缓冲施加全部激活压平区域，返回压平后新缓冲与受影响顶点数。
   * 首次调用自动缓存原始快照，后续可通过 `restore()` 逐位还原。
   */
  applyToPositions(
    positions: Float32Array,
    stride: number = 3,
    originOffset?: Cartesian3,
  ): FlattenApplyResult {
    const safeStride = Math.max(3, Math.floor(stride));
    if (!this._originalSnapshot || this._originalSnapshot.length !== positions.length) {
      this._originalSnapshot = new Float32Array(positions);
    }
    const source = this._originalSnapshot;
    const out = new Float32Array(source);
    const active = Array.from(this._regions.values()).filter((r) => r.enabled !== false);
    const totalVertexCount = Math.floor(source.length / safeStride);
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
      const wx = source[base] + ox;
      const wy = source[base + 1] + oy;
      const wz = source[base + 2] + oz;

      // 归一化 ECEF → 米制 → 大地坐标（TRUE WGS84 椭球逆解）。
      // 注意 `Cartographic.height` 为归一化单位（1 = EARTH_SCALE 米），须乘回米制。
      tmpCart.x = wx * Measure.EARTH_SCALE;
      tmpCart.y = wy * Measure.EARTH_SCALE;
      tmpCart.z = wz * Measure.EARTH_SCALE;
      const geoResult = Cartographic.fromCartesian(tmpCart, tmpGeo);
      const lon = geoResult.longitude * RAD2DEG;
      const lat = geoResult.latitude * RAD2DEG;
      let h = geoResult.height * Measure.EARTH_SCALE;
      let touched = false;

      for (const r of active) {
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

      if (touched) {
        ecefFromLonLatHeight(lon, lat, h, ecefOut);
        out[base] = ecefOut[0] - ox;
        out[base + 1] = ecefOut[1] - oy;
        out[base + 2] = ecefOut[2] - oz;
        modifiedVertexCount++;
      }
    }

    return { positions: out, modifiedVertexCount, totalVertexCount };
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

  /** 按归一化 ECEF 拾取世界坐标命中测试。 */
  pickByEcef(ecefNormalized: Cartesian3): ClassificationVolume | null {
    const m = new Cartesian3(
      ecefNormalized.x * Measure.EARTH_SCALE,
      ecefNormalized.y * Measure.EARTH_SCALE,
      ecefNormalized.z * Measure.EARTH_SCALE,
    );
    const geo = Cartographic.fromCartesian(m);
    const RAD2DEG = 180 / Math.PI;
    return this.pickByLonLatHeight(
      geo.longitude * RAD2DEG,
      geo.latitude * RAD2DEG,
      geo.height * Measure.EARTH_SCALE,
    );
  }

  select(id: string | null): ClassificationVolume | null {
    const next = id && this._volumes.has(id) ? id : null;
    if (next !== this._selectedId) {
      this._selectedId = next;
      this._emit();
    }
    return this.selected;
  }

  hover(id: string | null): ClassificationVolume | null {
    const next = id && this._volumes.has(id) ? id : null;
    if (next !== this._hoveredId) {
      this._hoveredId = next;
      this._emit();
    }
    return this.hovered;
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
