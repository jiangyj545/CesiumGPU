import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { Matrix4 } from '../math/Matrix4';
import { Measure } from '../analysis/Measure';

export type GizmoMode = 'translate' | 'rotate' | 'scale';
export type GizmoAxis = 'x' | 'y' | 'z';

export interface GizmoAxesBasis {
  origin: Cartesian3;
  /** 局部东向单位轴 (+X，红)。 */
  axisX: Cartesian3;
  /** 局部北向单位轴 (+Y，绿)。 */
  axisY: Cartesian3;
  /** 局部天顶单位轴 (+Z，蓝)。 */
  axisZ: Cartesian3;
  /** 归一化 ECEF 轴长。 */
  axisLengthNorm: number;
  /** 三轴线段端点 `[start, end]`（便于线框渲染）。 */
  lines: Record<GizmoAxis, [Cartesian3, Cartesian3]>;
  /** 三轴旋转圆环采样点（每轴 33 点闭合）。 */
  rings: Record<GizmoAxis, Cartesian3[]>;
}

export interface GizmoTransformState {
  mode: GizmoMode;
  positionEcef: Cartesian3;
  /** 局部 ENU 累计位移（米）。 */
  translationMeters: [number, number, number];
  /** 绕局部 ENU XYZ 轴旋转弧度。 */
  rotationRad: [number, number, number];
  /** 局部 XYZ 轴缩放倍率（> 0）。 */
  scale: [number, number, number];
  /** 合成局部变换 4×4 矩阵。 */
  localMatrix: Matrix4;
}

const EARTH_SCALE = Measure.EARTH_SCALE;

function dot(a: Cartesian3, b: Cartesian3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross(a: Cartesian3, b: Cartesian3): Cartesian3 {
  return new Cartesian3(
    a.y * b.z - a.z * b.y,
    a.z * b.x - a.x * b.z,
    a.x * b.y - a.y * b.x,
  );
}

function normalize(v: Cartesian3): Cartesian3 {
  const m = Cartesian3.magnitude(v);
  if (m < 1e-15) return new Cartesian3(0, 0, 1);
  return new Cartesian3(v.x / m, v.y / m, v.z / m);
}

function addScaled(a: Cartesian3, b: Cartesian3, s: number): Cartesian3 {
  return new Cartesian3(a.x + b.x * s, a.y + b.y * s, a.z + b.z * s);
}

/**
 * 构建指定归一化 ECEF 锚点处的局部 ENU 三轴操纵器几何（线段 + 旋转圆环）。
 */
export function buildGizmoAxes(originEcef: Cartesian3, scaleMeters: number = 100): GizmoAxesBasis {
  const safeScale = Number.isFinite(scaleMeters) ? Math.max(1, scaleMeters) : 100;
  const lenNorm = safeScale / EARTH_SCALE;

  const m = new Cartesian3(
    originEcef.x * EARTH_SCALE,
    originEcef.y * EARTH_SCALE,
    originEcef.z * EARTH_SCALE,
  );
  const geo = Cartographic.fromCartesian(m);
  const lon = geo.longitude;
  const lat = geo.latitude;

  const axisX = normalize(new Cartesian3(-Math.sin(lon), Math.cos(lon), 0));
  const axisY = normalize(
    new Cartesian3(
      -Math.sin(lat) * Math.cos(lon),
      -Math.sin(lat) * Math.sin(lon),
      Math.cos(lat),
    ),
  );
  const axisZ = normalize(
    new Cartesian3(
      Math.cos(lat) * Math.cos(lon),
      Math.cos(lat) * Math.sin(lon),
      Math.sin(lat),
    ),
  );

  const origin = new Cartesian3(originEcef.x, originEcef.y, originEcef.z);
  const lines: Record<GizmoAxis, [Cartesian3, Cartesian3]> = {
    x: [origin, addScaled(origin, axisX, lenNorm)],
    y: [origin, addScaled(origin, axisY, lenNorm)],
    z: [origin, addScaled(origin, axisZ, lenNorm)],
  };

  const buildRing = (u: Cartesian3, v: Cartesian3): Cartesian3[] => {
    const pts: Cartesian3[] = [];
    const segs = 32;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const ca = Math.cos(a) * lenNorm;
      const sa = Math.sin(a) * lenNorm;
      pts.push(
        new Cartesian3(
          origin.x + u.x * ca + v.x * sa,
          origin.y + u.y * ca + v.y * sa,
          origin.z + u.z * ca + v.z * sa,
        ),
      );
    }
    return pts;
  };

  const rings: Record<GizmoAxis, Cartesian3[]> = {
    x: buildRing(axisY, axisZ),
    y: buildRing(axisZ, axisX),
    z: buildRing(axisX, axisY),
  };

  return { origin, axisX, axisY, axisZ, axisLengthNorm: lenNorm, lines, rings };
}

/** 计算射线 `(ro, rd)` 到线段 `(a, b)` 的最近距离与线段参数 `t ∈ [0, 1]`。 */
function rayToSegmentDistance(
  ro: Cartesian3,
  rd: Cartesian3,
  a: Cartesian3,
  b: Cartesian3,
): { dist: number; segT: number } {
  const dir = normalize(rd);
  const seg = new Cartesian3(b.x - a.x, b.y - a.y, b.z - a.z);
  const w0 = new Cartesian3(ro.x - a.x, ro.y - a.y, ro.z - a.z);
  const a1 = dot(dir, dir);
  const b1 = dot(dir, seg);
  const c1 = dot(seg, seg);
  const d1 = dot(dir, w0);
  const e1 = dot(seg, w0);
  const denom = a1 * c1 - b1 * b1;

  let s = 0;
  let t = 0;
  if (denom > 1e-18) {
    s = Math.max(0, (b1 * e1 - c1 * d1) / denom);
    t = Math.max(0, Math.min(1, (a1 * e1 - b1 * d1) / denom));
  } else {
    t = c1 > 1e-18 ? Math.max(0, Math.min(1, e1 / c1)) : 0;
    s = Math.max(0, -d1 + b1 * t);
  }
  const pRay = addScaled(ro, dir, s);
  const pSeg = addScaled(a, seg, t);
  const dist = Math.hypot(pRay.x - pSeg.x, pRay.y - pSeg.y, pRay.z - pSeg.z);
  return { dist, segT: t };
}

/** 射线与平面 `(planeOrigin, planeNormal)` 求交，返回交点（平行或背后返回 null）。 */
function intersectRayPlane(
  ro: Cartesian3,
  rd: Cartesian3,
  planeOrigin: Cartesian3,
  planeNormal: Cartesian3,
): Cartesian3 | null {
  const dir = normalize(rd);
  const denom = dot(dir, planeNormal);
  if (Math.abs(denom) < 1e-9) return null;
  const diff = new Cartesian3(
    planeOrigin.x - ro.x,
    planeOrigin.y - ro.y,
    planeOrigin.z - ro.z,
  );
  const t = dot(diff, planeNormal) / denom;
  if (t < 0) return null;
  return addScaled(ro, dir, t);
}

/** 计算射线在指定轴直线上的最近投影标量参数（相对于 origin，归一化 ECEF）。 */
function projectRayOntoAxis(
  ro: Cartesian3,
  rd: Cartesian3,
  origin: Cartesian3,
  axisDir: Cartesian3,
): number {
  const d = normalize(rd);
  const a = normalize(axisDir);
  const w0 = new Cartesian3(ro.x - origin.x, ro.y - origin.y, ro.z - origin.z);
  const b = dot(d, a);
  const denom = 1 - b * b;
  const d1 = dot(d, w0);
  const e1 = dot(a, w0);
  if (Math.abs(denom) < 1e-12) return e1;
  return (e1 - b * d1) / denom;
}

/**
 * 射线拾取最接近的操纵轴（`'x' | 'y' | 'z' | null`）。
 */
export function pickGizmoAxis(
  rayOrigin: Cartesian3,
  rayDir: Cartesian3,
  originEcef: Cartesian3,
  scaleMeters: number,
  mode: GizmoMode,
  hitToleranceRatio: number = 0.18,
): GizmoAxis | null {
  const basis = buildGizmoAxes(originEcef, scaleMeters);
  const tol = basis.axisLengthNorm * Math.max(0.02, hitToleranceRatio);
  const axes: GizmoAxis[] = ['x', 'y', 'z'];

  let bestAxis: GizmoAxis | null = null;
  let bestDist = tol;

  if (mode === 'rotate') {
    const normals: Record<GizmoAxis, Cartesian3> = {
      x: basis.axisX,
      y: basis.axisY,
      z: basis.axisZ,
    };
    for (const ax of axes) {
      const hit = intersectRayPlane(rayOrigin, rayDir, basis.origin, normals[ax]);
      if (!hit) continue;
      const r = Math.hypot(hit.x - basis.origin.x, hit.y - basis.origin.y, hit.z - basis.origin.z);
      const err = Math.abs(r - basis.axisLengthNorm);
      if (err < bestDist) {
        bestDist = err;
        bestAxis = ax;
      }
    }
    return bestAxis;
  }

  for (const ax of axes) {
    const [a, b] = basis.lines[ax];
    const { dist } = rayToSegmentDistance(rayOrigin, rayDir, a, b);
    if (dist < bestDist) {
      bestDist = dist;
      bestAxis = ax;
    }
  }
  return bestAxis;
}

/**
 * TransformGizmo - 三维 XYZ 轴交互变换操纵器（支持平移 / 旋转 / 缩放，纯数学解算无 DOM 强绑定）。
 */
export class TransformGizmo {
  mode: GizmoMode = 'translate';
  scaleMeters: number;
  positionEcef: Cartesian3;
  readonly translationMeters: [number, number, number] = [0, 0, 0];
  readonly rotationRad: [number, number, number] = [0, 0, 0];
  readonly scale: [number, number, number] = [1, 1, 1];

  onChange?: (state: GizmoTransformState) => void;

  private _activeAxis: GizmoAxis | null = null;
  private _dragStartScalar = 0;
  private _dragStartAngle = 0;
  private _dragStartPos = new Cartesian3();
  private _dragStartTrans: [number, number, number] = [0, 0, 0];
  private _dragStartRot: [number, number, number] = [0, 0, 0];
  private _dragStartScale: [number, number, number] = [1, 1, 1];
  private _dragBasis: GizmoAxesBasis | null = null;

  constructor(originEcef: Cartesian3, scaleMeters: number = 100) {
    this.positionEcef = new Cartesian3(originEcef.x, originEcef.y, originEcef.z);
    this.scaleMeters = Math.max(1, scaleMeters);
  }

  get activeAxis(): GizmoAxis | null {
    return this._activeAxis;
  }

  getAxes(): GizmoAxesBasis {
    return buildGizmoAxes(this.positionEcef, this.scaleMeters);
  }

  pick(rayOrigin: Cartesian3, rayDir: Cartesian3): GizmoAxis | null {
    return pickGizmoAxis(rayOrigin, rayDir, this.positionEcef, this.scaleMeters, this.mode);
  }

  beginDrag(axis: GizmoAxis, rayOrigin: Cartesian3, rayDir: Cartesian3): void {
    this._activeAxis = axis;
    const basis = this.getAxes();
    this._dragBasis = basis;
    this._dragStartPos = new Cartesian3(this.positionEcef.x, this.positionEcef.y, this.positionEcef.z);
    this._dragStartTrans = [...this.translationMeters];
    this._dragStartRot = [...this.rotationRad];
    this._dragStartScale = [...this.scale];

    const axVec = this._axisVector(basis, axis);
    if (this.mode === 'rotate') {
      this._dragStartAngle = this._computePlaneAngle(basis, axis, rayOrigin, rayDir);
    } else {
      this._dragStartScalar = projectRayOntoAxis(rayOrigin, rayDir, basis.origin, axVec);
    }
  }

  updateDrag(rayOrigin: Cartesian3, rayDir: Cartesian3): GizmoTransformState {
    if (!this._activeAxis || !this._dragBasis) {
      return this.getState();
    }
    const axis = this._activeAxis;
    const axIdx = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;
    const basis = this._dragBasis;
    const axVec = this._axisVector(basis, axis);

    if (this.mode === 'translate') {
      const currScalar = projectRayOntoAxis(rayOrigin, rayDir, basis.origin, axVec);
      const deltaNorm = currScalar - this._dragStartScalar;
      const deltaMeters = deltaNorm * EARTH_SCALE;
      this.translationMeters[axIdx] = this._dragStartTrans[axIdx] + deltaMeters;
      this.positionEcef.x = this._dragStartPos.x + axVec.x * deltaNorm;
      this.positionEcef.y = this._dragStartPos.y + axVec.y * deltaNorm;
      this.positionEcef.z = this._dragStartPos.z + axVec.z * deltaNorm;
    } else if (this.mode === 'rotate') {
      const currAngle = this._computePlaneAngle(basis, axis, rayOrigin, rayDir);
      let dAngle = currAngle - this._dragStartAngle;
      while (dAngle > Math.PI) dAngle -= Math.PI * 2;
      while (dAngle < -Math.PI) dAngle += Math.PI * 2;
      this.rotationRad[axIdx] = this._dragStartRot[axIdx] + dAngle;
    } else {
      const currScalar = projectRayOntoAxis(rayOrigin, rayDir, basis.origin, axVec);
      const ratio = (currScalar - this._dragStartScalar) / Math.max(1e-9, basis.axisLengthNorm);
      this.scale[axIdx] = Math.max(0.05, this._dragStartScale[axIdx] * (1 + ratio));
    }

    const st = this.getState();
    this.onChange?.(st);
    return st;
  }

  endDrag(): void {
    this._activeAxis = null;
    this._dragBasis = null;
  }

  getState(): GizmoTransformState {
    const [tx, ty, tz] = this.translationMeters;
    const [rx, ry, rz] = this.rotationRad;
    const [sx, sy, sz] = this.scale;

    const cx = Math.cos(rx), sxr = Math.sin(rx);
    const cy = Math.cos(ry), syr = Math.sin(ry);
    const cz = Math.cos(rz), szr = Math.sin(rz);

    // 合成 Rz * Ry * Rx * Scale + Translation（列主序）
    const m = Matrix4.fromArray([
      (cz * cy) * sx,
      (szr * cy) * sx,
      (-syr) * sx,
      0,

      (cz * syr * sxr - szr * cx) * sy,
      (szr * syr * sxr + cz * cx) * sy,
      (cy * sxr) * sy,
      0,

      (cz * syr * cx + szr * sxr) * sz,
      (szr * syr * cx - cz * sxr) * sz,
      (cy * cx) * sz,
      0,

      tx,
      ty,
      tz,
      1,
    ]);

    return {
      mode: this.mode,
      positionEcef: new Cartesian3(this.positionEcef.x, this.positionEcef.y, this.positionEcef.z),
      translationMeters: [tx, ty, tz],
      rotationRad: [rx, ry, rz],
      scale: [sx, sy, sz],
      localMatrix: m,
    };
  }

  private _axisVector(basis: GizmoAxesBasis, axis: GizmoAxis): Cartesian3 {
    return axis === 'x' ? basis.axisX : axis === 'y' ? basis.axisY : basis.axisZ;
  }

  private _computePlaneAngle(
    basis: GizmoAxesBasis,
    axis: GizmoAxis,
    ro: Cartesian3,
    rd: Cartesian3,
  ): number {
    const normal = this._axisVector(basis, axis);
    const u = axis === 'x' ? basis.axisY : axis === 'y' ? basis.axisZ : basis.axisX;
    const v = normalize(cross(normal, u));
    const hit = intersectRayPlane(ro, rd, basis.origin, normal);
    if (!hit) return 0;
    const rel = new Cartesian3(hit.x - basis.origin.x, hit.y - basis.origin.y, hit.z - basis.origin.z);
    return Math.atan2(dot(rel, v), dot(rel, u));
  }
}
