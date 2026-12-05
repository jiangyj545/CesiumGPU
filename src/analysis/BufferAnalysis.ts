import { ecefFromLonLatHeight } from '../terrain/TerrainProvider';
import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import { pointInPolygon2D } from './TerrainModification';

/**
 * BufferAnalysis —— 缓冲区分析（点 / 线 / 面 + 并集 / 融合），纯计算、不渲染。
 *
 * 大白话：给一个点、一条线或一个多边形，按要求距离向外（或向内）「长」出一圈边界。
 * 专业说法：缓冲区 = 几何体与半径 d 的圆盘做 Minkowski 和（多边形 ⊕ 圆盘）得到的区域；
 * 负距离即内缩（腐蚀，多边形 ⊖ 圆盘）。
 *
 * 实现路线（点 / 线 / 面 / 并集 / 融合统一）：
 * 1. 几何投到以质心为原点的**局部 ENU 切平面**（`ecefFromLonLatHeight` → 与东 / 北基向量
 *    点积，得到米制 `(e, n)`）——经纬度差与米不是线性关系（经度 1° ≈ 111 km·cos(lat)），
 *    所以不能直接在经纬度上加加减减；
 * 2. 在包围盒栅格上求**有符号距离场（SDF，负值 = 缓冲区内部）**；
 * 3. Marching Squares 取零等值线成环（「内部在行进方向左侧」约定 → 外环逆时针、洞顺时针）；
 * 4. Douglas–Peucker 抽稀（容差 = 格距 / 4，直线边回到精确直线）；
 * 5. 反投回经纬度（`Cartographic.fromCartesian`，米制 ECEF 入参）。
 *
 * 栅格化的好处：自相交（线自折回头、细长多边形内缩被切断）、多部件、带洞、并集 / 融合
 * 全靠同一套「距离场取零等值线」机制，不需要多边形裁剪算法。精度由格距 `cellSizeM`
 * 控制（缺省 5 m）：直线边上的等值点落在真实偏移线上（距离沿格边线性），圆弧的
 * 位置误差 ≈ cell²/(8r)（r = 500 m、cell = 5 m 时约 6 mm）。
 *
 * 点缓冲是解析圆（`segments` 边形，缺省 32；面积比 πr² 低 0.64%），不经栅格。
 */

/** 经纬度点 `[lonDeg, latDeg]`。 */
export type LonLat = [number, number];

/** 一个缓冲区部件：外环（逆时针）+ 洞（顺时针）。环不重复首点。 */
export interface BufferPolygon {
  /** 外环节点（逆时针，米制 ENU 平面意义下）。 */
  outer: LonLat[];
  /** 洞环节点（每个顺时针）。 */
  holes: LonLat[][];
  /** 面积（m²）= 外环面积 − 洞面积（局部切平面鞋带公式）。 */
  areaM2: number;
  /**
   * 多部件结果（如内缩把细长多边形切断成几块）：全部部件按面积降序，`parts[0]` 与本对象
   * 的 `outer / holes / areaM2` 内容相同。单部件时不设置。
   */
  parts?: BufferPolygon[];
}

/** 栅格化选项。 */
export interface BufferOptions {
  /** 栅格格距（米）。缺省 5；特征尺寸（半径 / 距离）不足 16 格时自动加密到其 1/16。 */
  cellSizeM?: number;
  /** 栅格节点数上限（防失控）。缺省 1000000；超限时按面积比例放大格距。 */
  maxCells?: number;
}

/** 线缓冲选项。 */
export interface BufferLineOptions extends BufferOptions {
  /**
   * 端头样式：`'round'`（缺省，半圆端头）或 `'flat'`（平头：整体与两端点的垂直半平面相交，
   * 直线段的平头缓冲就是精确矩形）。
   */
  cap?: 'round' | 'flat';
  /**
   * 兼容参数：栅格路线下圆弧精度由 `cellSizeM` 决定，本值不参与计算
   * （解析圆的边数只在 {@link bufferPoint} 的 `segments` 上有意义）。
   */
  segments?: number;
}

/** 并集 / 融合的输入：带洞部件，或单个外环。 */
export type BufferRingInput = BufferPolygon | readonly (readonly [number, number])[];

/** 平面点（局部 ENU，米）`[east, north]`。 */
type Pt2 = [number, number];

/** 局部 ENU 标架（原点 ECEF 米制 + 东 / 北单位向量）。 */
interface EnuBasis {
  p0: [number, number, number];
  east: [number, number, number];
  north: [number, number, number];
}

/** 标架 + 栅格。 */
interface EnuFrame extends EnuBasis {
  /** 栅格左下角（米，相对原点）。 */
  minE: number;
  minN: number;
  cell: number;
  nx: number;
  ny: number;
}

interface BBox2 {
  minE: number;
  minN: number;
  maxE: number;
  maxN: number;
}

const EARTH_A = 6378137.0;
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const DEFAULT_CELL_M = 5;
const DEFAULT_MAX_CELLS = 1000000;
const MIN_CELL_M = 0.01;
/** 面积小于一个格的该倍数的环视为栅格噪声丢弃。 */
const MIN_RING_AREA_FACTOR = 0.01;
/** 输入环顶点数超过它时先按格距 / 4 抽稀再做距离场（输出精度本就受格距限制）。 */
const DENSE_RING_VERTICES = 64;

// ── 局部 ENU 标架 ────────────────────────────────────────────────────────────

function basisAt(lonDeg: number, latDeg: number): EnuBasis {
  const lon = lonDeg * DEG2RAD;
  const lat = latDeg * DEG2RAD;
  const cl = Math.cos(lat);
  const sl = Math.sin(lat);
  const co = Math.cos(lon);
  const so = Math.sin(lon);
  const o: [number, number, number] = [0, 0, 0];
  ecefFromLonLatHeight(lonDeg, latDeg, 0, o);
  return {
    p0: [o[0] * EARTH_A, o[1] * EARTH_A, o[2] * EARTH_A],
    east: [-so, co, 0],
    north: [-sl * co, -sl * so, cl],
  };
}

const _tmpEcef: [number, number, number] = [0, 0, 0];

/** 经纬度 → 切平面米制坐标 `(e, n)`。 */
function toEnu(f: EnuBasis, lon: number, lat: number): Pt2 {
  ecefFromLonLatHeight(lon, lat, 0, _tmpEcef);
  const dx = _tmpEcef[0] * EARTH_A - f.p0[0];
  const dy = _tmpEcef[1] * EARTH_A - f.p0[1];
  const dz = _tmpEcef[2] * EARTH_A - f.p0[2];
  return [
    dx * f.east[0] + dy * f.east[1] + dz * f.east[2],
    dx * f.north[0] + dy * f.north[1] + dz * f.north[2],
  ];
}

/** 切平面米制坐标 → 经纬度（切平面点略高于椭球面 d²/2R，反解后丢弃高度）。 */
function fromEnu(f: EnuBasis, e: number, n: number): LonLat {
  const x = f.p0[0] + e * f.east[0] + n * f.north[0];
  const y = f.p0[1] + e * f.east[1] + n * f.north[1];
  const z = f.p0[2] + e * f.east[2] + n * f.north[2];
  const c = Cartographic.fromCartesian(new Cartesian3(x, y, z));
  return [c.longitude * RAD2DEG, c.latitude * RAD2DEG];
}

/**
 * 建标架 + 栅格：覆盖 `[minE,maxE]×[minN,maxN]` 向四周各留 `basePad + 3·cell` 的边距
 * （零等值线离几何体最远 `basePad`，边距保证边界上场值为正、等值线必闭合）。
 * 节点数超过 `maxCells` 时按面积比例放大格距后重算。
 */
function makeFrame(
  lon0: number,
  lat0: number,
  box: BBox2,
  basePad: number,
  cellWanted: number,
  maxCells: number,
): EnuFrame {
  const basis = basisAt(lon0, lat0);
  let cell = Math.max(MIN_CELL_M, cellWanted);
  let minE = 0;
  let minN = 0;
  let nx = 2;
  let ny = 2;
  for (let iter = 0; iter < 8; iter++) {
    const pad = basePad + 3 * cell;
    minE = box.minE - pad;
    minN = box.minN - pad;
    nx = Math.max(2, Math.ceil((box.maxE - box.minE + 2 * pad) / cell) + 1);
    ny = Math.max(2, Math.ceil((box.maxN - box.minN + 2 * pad) / cell) + 1);
    const count = nx * ny;
    if (count <= maxCells) break;
    cell *= Math.sqrt(count / maxCells);
  }
  return { ...basis, minE, minN, cell, nx, ny };
}

// ── 输入清洗 ─────────────────────────────────────────────────────────────────

function assertFinitePoint(p: readonly [number, number], what: string): void {
  if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) {
    throw new Error(`BufferAnalysis: ${what} 含非有限经纬度 [${p ? `${p[0]}, ${p[1]}` : 'null'}]`);
  }
}

function dedupe(pts: readonly (readonly [number, number])[], what: string): Pt2[] {
  if (!Array.isArray(pts)) {
    throw new Error(`BufferAnalysis: ${what} 必须是 [lon, lat] 数组`);
  }
  const out: Pt2[] = [];
  for (const p of pts) {
    assertFinitePoint(p, what);
    const last = out[out.length - 1];
    if (!last || Math.abs(last[0] - p[0]) > 1e-13 || Math.abs(last[1] - p[1]) > 1e-13) {
      out.push([p[0], p[1]]);
    }
  }
  return out;
}

/** 去掉连续重复点与闭合重复点（多边形环）。 */
function cleanRing(pts: readonly (readonly [number, number])[], what: string): Pt2[] {
  const out = dedupe(pts, what);
  if (out.length >= 2) {
    const a = out[0];
    const b = out[out.length - 1];
    if (Math.abs(a[0] - b[0]) <= 1e-13 && Math.abs(a[1] - b[1]) <= 1e-13) out.pop();
  }
  return out;
}

function bboxOf(rings: readonly (readonly Pt2[])[]): BBox2 {
  const b: BBox2 = { minE: Infinity, minN: Infinity, maxE: -Infinity, maxN: -Infinity };
  for (const ring of rings) {
    for (const [e, n] of ring) {
      if (e < b.minE) b.minE = e;
      if (e > b.maxE) b.maxE = e;
      if (n < b.minN) b.minN = n;
      if (n > b.maxN) b.maxN = n;
    }
  }
  if (!Number.isFinite(b.minE)) {
    throw new Error('BufferAnalysis: 几何为空，无法确定包围盒');
  }
  return b;
}

function centroidLonLat(pts: readonly (readonly [number, number])[]): LonLat {
  let lon = 0;
  let lat = 0;
  for (const p of pts) {
    lon += p[0];
    lat += p[1];
  }
  return [lon / pts.length, lat / pts.length];
}

// ── 平面几何 ─────────────────────────────────────────────────────────────────

function signedArea(r: readonly Pt2[]): number {
  let a = 0;
  for (let i = 0, n = r.length; i < n; i++) {
    const p = r[i];
    const q = r[(i + 1) % n];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return a * 0.5;
}

function segDist(x: number, y: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax;
  const dy = by - ay;
  const l2 = dx * dx + dy * dy;
  let t = 0;
  if (l2 > 0) {
    t = ((x - ax) * dx + (y - ay) * dy) / l2;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
  }
  const px = ax + t * dx - x;
  const py = ay + t * dy - y;
  return Math.sqrt(px * px + py * py);
}

/**
 * 点到简单多边形环的有符号距离（内负外正）。距离 = 到各边线段的最短距离；
 * 内外用射线法（even-odd）。环顺逆时针都可。
 */
function signedDistRing(x: number, y: number, ring: readonly Pt2[]): number {
  const n = ring.length;
  let minD2 = Infinity;
  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const ax = ring[j][0];
    const ay = ring[j][1];
    const bx = ring[i][0];
    const by = ring[i][1];
    if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) {
      inside = !inside;
    }
    const dx = bx - ax;
    const dy = by - ay;
    const l2 = dx * dx + dy * dy;
    let t = 0;
    if (l2 > 0) {
      t = ((x - ax) * dx + (y - ay) * dy) / l2;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
    }
    const px = ax + t * dx - x;
    const py = ay + t * dy - y;
    const d2 = px * px + py * py;
    if (d2 < minD2) minD2 = d2;
  }
  const d = Math.sqrt(minD2);
  return inside ? -d : d;
}

/** 折线缓冲的距离场：到折线最短距离 − r；平头再与两端点的垂直半平面取 max。 */
function makeLineSdf(pts: readonly Pt2[], r: number, flatCap: boolean): (x: number, y: number) => number {
  let t0x = 0;
  let t0y = 0;
  let t1x = 0;
  let t1y = 0;
  if (flatCap && pts.length >= 2) {
    const a = pts[0];
    const b = pts[1];
    const l0 = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    t0x = (b[0] - a[0]) / l0;
    t0y = (b[1] - a[1]) / l0;
    const p = pts[pts.length - 2];
    const q = pts[pts.length - 1];
    const l1 = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1;
    t1x = (q[0] - p[0]) / l1;
    t1y = (q[1] - p[1]) / l1;
  }
  const start = pts[0];
  const end = pts[pts.length - 1];
  return (x, y) => {
    let d = Infinity;
    for (let i = 0; i + 1 < pts.length; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      const sd = segDist(x, y, a[0], a[1], b[0], b[1]);
      if (sd < d) d = sd;
    }
    d -= r;
    if (flatCap) {
      // 两端垂直半平面的 SDF（内部为负）：起点侧 −(p−a)·t0，终点侧 −(q−p)·t1
      const s0 = (start[0] - x) * t0x + (start[1] - y) * t0y;
      if (s0 > d) d = s0;
      const s1 = (x - end[0]) * t1x + (y - end[1]) * t1y;
      if (s1 > d) d = s1;
    }
    return d;
  };
}

/** 带洞多边形集合的并集距离场：部件 = max(外环, 各洞取反) 再减偏移，部件之间取 min。 */
function makeUnionSdf(
  parts: readonly { outer: Pt2[]; holes: Pt2[][] }[],
  offsetM: number,
): (x: number, y: number) => number {
  return (x, y) => {
    let union = Infinity;
    for (const part of parts) {
      let d = signedDistRing(x, y, part.outer) - offsetM;
      for (const hole of part.holes) {
        const hd = -(signedDistRing(x, y, hole) - offsetM);
        if (hd > d) d = hd;
      }
      if (d < union) union = d;
    }
    return union;
  };
}

// ── 栅格化 + Marching Squares ────────────────────────────────────────────────

function rasterize(sdf: (x: number, y: number) => number, f: EnuFrame): Pt2[][] {
  const { nx, ny, cell, minE, minN } = f;
  const field = new Float32Array(nx * ny);
  for (let iy = 0; iy < ny; iy++) {
    const y = minN + iy * cell;
    const row = iy * nx;
    for (let ix = 0; ix < nx; ix++) {
      field[row + ix] = sdf(minE + ix * cell, y);
    }
  }
  return marchingSquaresRings(field, f);
}

/**
 * Marching Squares 零等值线成环。约定「场值 < 0 为内部」，16 case 的线段方向统一取
 * 「内部在行进方向左侧」——外环自然逆时针、洞自然顺时针。
 * 角点编号 SW=bit0、SE=bit1、NE=bit2、NW=bit3；节点坐标 = (minE + ix·cell, minN + iy·cell)。
 * 等值点用所在格边的整数键标识（相邻格共享边算出同一个点），按键哈希串联，O(段数)。
 */
function marchingSquaresRings(field: Float32Array, f: EnuFrame): Pt2[][] {
  const { nx, ny, cell, minE, minN } = f;
  const ax: number[] = [];
  const ay: number[] = [];
  const bx: number[] = [];
  const by: number[] = [];
  const ka: number[] = [];
  const kb: number[] = [];
  /** 格边上的等值点 `[e, n, edgeKey]`；`va/vb` = 边两端的场值，内插 t = va / (va − vb)。 */
  const bottom = (ix: number, iy: number, va: number, vb: number): [number, number, number] => {
    const t = va / (va - vb);
    return [minE + (ix + t) * cell, minN + iy * cell, (iy * nx + ix) * 2];
  };
  const top = (ix: number, iy: number, va: number, vb: number): [number, number, number] => {
    const t = va / (va - vb);
    return [minE + (ix + t) * cell, minN + (iy + 1) * cell, ((iy + 1) * nx + ix) * 2];
  };
  const left = (ix: number, iy: number, va: number, vb: number): [number, number, number] => {
    const t = va / (va - vb);
    return [minE + ix * cell, minN + (iy + t) * cell, (iy * nx + ix) * 2 + 1];
  };
  const right = (ix: number, iy: number, va: number, vb: number): [number, number, number] => {
    const t = va / (va - vb);
    return [minE + (ix + 1) * cell, minN + (iy + t) * cell, (iy * nx + ix + 1) * 2 + 1];
  };
  const add = (a: [number, number, number], b: [number, number, number]): void => {
    ax.push(a[0]);
    ay.push(a[1]);
    ka.push(a[2]);
    bx.push(b[0]);
    by.push(b[1]);
    kb.push(b[2]);
  };

  for (let iy = 0; iy < ny - 1; iy++) {
    for (let ix = 0; ix < nx - 1; ix++) {
      const v0 = field[iy * nx + ix];
      const v1 = field[iy * nx + ix + 1];
      const v2 = field[(iy + 1) * nx + ix + 1];
      const v3 = field[(iy + 1) * nx + ix];
      const code = (v0 < 0 ? 1 : 0) | (v1 < 0 ? 2 : 0) | (v2 < 0 ? 4 : 0) | (v3 < 0 ? 8 : 0);
      switch (code) {
        case 1: add(bottom(ix, iy, v0, v1), left(ix, iy, v0, v3)); break;
        case 2: add(right(ix, iy, v1, v2), bottom(ix, iy, v0, v1)); break;
        case 3: add(right(ix, iy, v1, v2), left(ix, iy, v0, v3)); break;
        case 4: add(top(ix, iy, v3, v2), right(ix, iy, v1, v2)); break;
        case 5: add(bottom(ix, iy, v0, v1), left(ix, iy, v0, v3)); add(top(ix, iy, v3, v2), right(ix, iy, v1, v2)); break;
        case 6: add(top(ix, iy, v3, v2), bottom(ix, iy, v0, v1)); break;
        case 7: add(top(ix, iy, v3, v2), left(ix, iy, v0, v3)); break;
        case 8: add(left(ix, iy, v0, v3), top(ix, iy, v3, v2)); break;
        case 9: add(bottom(ix, iy, v0, v1), top(ix, iy, v3, v2)); break;
        case 10: add(right(ix, iy, v1, v2), bottom(ix, iy, v0, v1)); add(left(ix, iy, v0, v3), top(ix, iy, v3, v2)); break;
        case 11: add(right(ix, iy, v1, v2), top(ix, iy, v3, v2)); break;
        case 12: add(left(ix, iy, v0, v3), right(ix, iy, v1, v2)); break;
        case 13: add(bottom(ix, iy, v0, v1), right(ix, iy, v1, v2)); break;
        case 14: add(left(ix, iy, v0, v3), bottom(ix, iy, v0, v1)); break;
        default: break;
      }
    }
  }

  const segCount = ax.length;
  const startMap = new Map<number, number>();
  for (let i = 0; i < segCount; i++) startMap.set(ka[i], i);
  const used = new Uint8Array(segCount);
  const rings: Pt2[][] = [];
  for (let i = 0; i < segCount; i++) {
    if (used[i]) continue;
    const ring: Pt2[] = [];
    let cur = i;
    while (!used[cur]) {
      used[cur] = 1;
      ring.push([ax[cur], ay[cur]]);
      const next = startMap.get(kb[cur]);
      if (next === undefined) break;
      cur = next;
    }
    if (ring.length >= 3) rings.push(ring);
  }
  return rings;
}

/** 闭合环的 Douglas–Peucker 抽稀：以离首点最远的点切成两段分别处理，首点保留。 */
export function simplifyRing(pts: readonly Pt2[], tol: number): Pt2[] {
  const n = pts.length;
  if (n < 5 || !(tol > 0)) return pts.map((p) => [p[0], p[1]] as Pt2);
  let far = 1;
  let farD2 = -1;
  for (let i = 1; i < n; i++) {
    const dx = pts[i][0] - pts[0][0];
    const dy = pts[i][1] - pts[0][1];
    const d2 = dx * dx + dy * dy;
    if (d2 > farD2) {
      farD2 = d2;
      far = i;
    }
  }
  const keep = new Uint8Array(n);
  keep[0] = 1;
  keep[far] = 1;
  const stack: [number, number][] = [[0, far], [far, n]];
  const tol2 = tol * tol;
  while (stack.length > 0) {
    const [i, j] = stack.pop() as [number, number];
    if (j - i < 2) continue;
    const ax = pts[i][0];
    const ay = pts[i][1];
    const bx = pts[j % n][0];
    const by = pts[j % n][1];
    const dx = bx - ax;
    const dy = by - ay;
    const l2 = dx * dx + dy * dy;
    let best = -1;
    let bestD2 = tol2;
    for (let k = i + 1; k < j; k++) {
      const px = pts[k][0] - ax;
      const py = pts[k][1] - ay;
      const cross = px * dy - py * dx;
      const d2 = l2 > 0 ? (cross * cross) / l2 : px * px + py * py;
      if (d2 > bestD2) {
        bestD2 = d2;
        best = k;
      }
    }
    if (best > 0) {
      keep[best] = 1;
      stack.push([i, best], [best, j]);
    }
  }
  const out: Pt2[] = [];
  for (let i = 0; i < n; i++) if (keep[i]) out.push([pts[i][0], pts[i][1]]);
  return out;
}

// ── 成环 → 部件 ─────────────────────────────────────────────────────────────

interface PartBuilder {
  ringIdx: number;
  outer: Pt2[];
  holes: Pt2[][];
  area: number;
  depth: number;
}

/**
 * 平面环集合 → 带洞部件：按「被多少个其它环包含」定深度（偶 = 外环、奇 = 洞），洞归属
 * 包含它的最深外环；外环统一逆时针、洞统一顺时针；转回经纬度。
 */
function finishParts(
  ringsIn: readonly (readonly Pt2[])[],
  f: EnuBasis,
  tol: number,
  minArea: number,
): BufferPolygon[] {
  const rings: Pt2[][] = [];
  const absArea: number[] = [];
  for (const r of ringsIn) {
    const s = tol > 0 ? simplifyRing(r, tol) : r.slice();
    const a = Math.abs(signedArea(s));
    if (s.length >= 3 && a > minArea) {
      rings.push(s);
      absArea.push(a);
    }
  }
  const n = rings.length;
  if (n === 0) return [];

  // inside[i][j] = 环 j 包含环 i 的首点；depth[i] = 包含环 i 的环数
  const inside: boolean[][] = [];
  const depth: number[] = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const row: boolean[] = new Array<boolean>(n).fill(false);
    const p = rings[i][0];
    for (let j = 0; j < n; j++) {
      if (j !== i && pointInPolygon2D(p[0], p[1], rings[j])) {
        row[j] = true;
        depth[i]++;
      }
    }
    inside.push(row);
  }

  const parts: PartBuilder[] = [];
  for (let i = 0; i < n; i++) {
    if (depth[i] % 2 === 0) {
      parts.push({ ringIdx: i, outer: rings[i], holes: [], area: absArea[i], depth: depth[i] });
    }
  }
  for (let i = 0; i < n; i++) {
    if (depth[i] % 2 === 1) {
      let parent: PartBuilder | undefined;
      for (const part of parts) {
        if (inside[i][part.ringIdx] && (!parent || part.depth > parent.depth)) parent = part;
      }
      if (parent) {
        parent.holes.push(rings[i]);
        parent.area -= absArea[i];
      }
    }
  }

  const orient = (ring: Pt2[], ccw: boolean): Pt2[] => {
    const a = signedArea(ring);
    return (ccw ? a < 0 : a > 0) ? ring.slice().reverse() : ring;
  };
  const toLonLat = (ring: Pt2[]): LonLat[] => ring.map(([e, nn]) => fromEnu(f, e, nn));

  const result: BufferPolygon[] = parts
    .sort((p, q) => q.area - p.area)
    .map((p) => ({
      outer: toLonLat(orient(p.outer, true)),
      holes: p.holes.map((h) => toLonLat(orient(h, false))),
      areaM2: p.area,
    }));
  if (result.length > 1) {
    const list: BufferPolygon[] = result.map((p) => ({ outer: p.outer, holes: p.holes, areaM2: p.areaM2 }));
    for (const p of result) p.parts = list;
  }
  return result;
}

/** 特征尺寸（半径 / 距离）不足 16 格时把格距加密到其 1/16，保证小缓冲的圆弧精度。 */
function resolveCell(cellWanted: number | undefined, featureM: number): number {
  if (cellWanted === undefined) return Math.min(DEFAULT_CELL_M, Math.max(MIN_CELL_M, featureM / 16));
  if (!Number.isFinite(cellWanted) || cellWanted <= 0) {
    throw new Error(`BufferAnalysis: cellSizeM 必须是 > 0 的有限数，收到 ${cellWanted}`);
  }
  return Math.min(cellWanted, Math.max(MIN_CELL_M, featureM / 16));
}

function resolveMaxCells(maxCells: number | undefined): number {
  if (maxCells === undefined) return DEFAULT_MAX_CELLS;
  if (!Number.isFinite(maxCells) || maxCells < 16) {
    throw new Error(`BufferAnalysis: maxCells 必须是 >= 16 的有限数，收到 ${maxCells}`);
  }
  return Math.floor(maxCells);
}

function emptyResult(what: string): BufferPolygon {
  console.warn(`BufferAnalysis: ${what} 结果为空（几何退化或距离过大）`);
  return { outer: [], holes: [], areaM2: 0 };
}

// ── 公共 API ─────────────────────────────────────────────────────────────────

/**
 * 点缓冲：解析圆（`segments` 边形，逆时针，第一点在正东）。
 * @param centerLonLat 中心 `[lonDeg, latDeg]`
 * @param radiusM 半径（米，> 0）
 * @param segments 边数（缺省 32；正 32 边形面积比 πr² 低 0.64%，要更高精度给 64 / 128）
 */
export function bufferPoint(
  centerLonLat: readonly [number, number],
  radiusM: number,
  segments = 32,
): BufferPolygon {
  assertFinitePoint(centerLonLat, 'centerLonLat');
  if (!Number.isFinite(radiusM) || radiusM <= 0) {
    throw new Error(`BufferAnalysis.bufferPoint: radiusM 必须是 > 0 的有限数，收到 ${radiusM}`);
  }
  const seg = Math.max(3, Math.min(4096, Math.floor(segments)));
  const basis = basisAt(centerLonLat[0], centerLonLat[1]);
  const ring: Pt2[] = [];
  for (let k = 0; k < seg; k++) {
    const a = (2 * Math.PI * k) / seg;
    ring.push([radiusM * Math.cos(a), radiusM * Math.sin(a)]);
  }
  const parts = finishParts([ring], basis, 0, 0);
  if (parts.length === 0) return emptyResult('bufferPoint');
  return parts[0];
}

/**
 * 线缓冲：折线两侧各外推 `radiusM`，圆端头（缺省）或平端头；自相交（折线回头处两臂
 * 靠得比 2r 近）由距离场天然合并成一个简单环。
 * @param lineLonLat 折线节点 `[lonDeg, latDeg][]`（≥ 2 个点；全部重合按点缓冲处理）
 * @param radiusM 半径（米，> 0）
 */
export function bufferLine(
  lineLonLat: readonly (readonly [number, number])[],
  radiusM: number,
  options?: BufferLineOptions,
): BufferPolygon {
  if (!Array.isArray(lineLonLat) || lineLonLat.length < 2) {
    throw new Error('BufferAnalysis.bufferLine: lineLonLat 至少需要 2 个点');
  }
  if (!Number.isFinite(radiusM) || radiusM <= 0) {
    throw new Error(`BufferAnalysis.bufferLine: radiusM 必须是 > 0 的有限数，收到 ${radiusM}`);
  }
  const maxCells = resolveMaxCells(options?.maxCells);
  const cell = resolveCell(options?.cellSizeM, radiusM);
  const origin = centroidLonLat(lineLonLat);
  const basis = basisAt(origin[0], origin[1]);
  const pts = dedupe(lineLonLat, 'lineLonLat').map(([lon, lat]) => toEnu(basis, lon, lat));
  if (pts.length === 1) {
    return bufferPoint([lineLonLat[0][0], lineLonLat[0][1]], radiusM, 64);
  }
  const f = makeFrame(origin[0], origin[1], bboxOf([pts]), radiusM, cell, maxCells);
  const rings = rasterize(makeLineSdf(pts, radiusM, options?.cap === 'flat'), f);
  const parts = finishParts(rings, f, 0.25 * f.cell, f.cell * f.cell * MIN_RING_AREA_FACTOR);
  if (parts.length === 0) return emptyResult('bufferLine');
  return parts[0];
}

/**
 * 面缓冲：`distanceM > 0` 外扩（Minkowski 和：直边外推、凸顶点圆角、凹顶点尖角），
 * `< 0` 内缩（凸顶点尖角、凹顶点圆角；比 2|d| 窄的部位被切断成多个部件，见 `parts`）。
 * @param polyLonLat 多边形环 `[lonDeg, latDeg][]`（≥ 3 个不重合顶点，顺逆时针均可，简单多边形）
 * @param distanceM 距离（米；0 返回多边形自身的简化环）
 */
export function bufferPolygon(
  polyLonLat: readonly (readonly [number, number])[],
  distanceM: number,
  options?: BufferOptions,
): BufferPolygon {
  if (!Number.isFinite(distanceM)) {
    throw new Error(`BufferAnalysis.bufferPolygon: distanceM 必须是有限数，收到 ${distanceM}`);
  }
  const maxCells = resolveMaxCells(options?.maxCells);
  const cell = resolveCell(options?.cellSizeM, Math.abs(distanceM) || DEFAULT_CELL_M * 16);
  const ring = cleanRing(polyLonLat, 'polyLonLat');
  if (ring.length < 3) {
    throw new Error('BufferAnalysis.bufferPolygon: polyLonLat 需要 ≥ 3 个不重合顶点');
  }
  const origin = centroidLonLat(ring);
  const basis = basisAt(origin[0], origin[1]);
  const pts = ring.map(([lon, lat]) => toEnu(basis, lon, lat));
  const f = makeFrame(origin[0], origin[1], bboxOf([pts]), Math.abs(distanceM), cell, maxCells);
  const rings = rasterize((x, y) => signedDistRing(x, y, pts) - distanceM, f);
  const parts = finishParts(rings, f, 0.25 * f.cell, f.cell * f.cell * MIN_RING_AREA_FACTOR);
  if (parts.length === 0) return emptyResult('bufferPolygon');
  return parts[0];
}

/** 把并集 / 融合输入统一成「外环 + 洞」的平面部件（稠密环先抽稀）。 */
function toEnuParts(
  input: BufferRingInput,
  basis: EnuBasis,
  denseTol: number,
): { outer: Pt2[]; holes: Pt2[][] }[] {
  const convert = (ring: readonly (readonly [number, number])[], what: string): Pt2[] => {
    const pts = cleanRing(ring, what).map(([lon, lat]) => toEnu(basis, lon, lat));
    return pts.length > DENSE_RING_VERTICES ? simplifyRing(pts, denseTol) : pts;
  };
  const isRing = (v: BufferRingInput): v is readonly (readonly [number, number])[] =>
    Array.isArray(v) && !('outer' in v);
  if (isRing(input)) {
    const outer = convert(input, 'ring');
    return outer.length >= 3 ? [{ outer, holes: [] }] : [];
  }
  if (!input || !('outer' in input) || !Array.isArray(input.outer)) {
    throw new Error('BufferAnalysis: 输入必须是 BufferPolygon 或 [lon, lat][] 环');
  }
  const outer = convert(input.outer, 'outer');
  if (outer.length < 3) return [];
  const holes: Pt2[][] = [];
  for (const h of input.holes ?? []) {
    const hole = convert(h, 'holes');
    if (hole.length >= 3) holes.push(hole);
  }
  return [{ outer, holes }];
}

/**
 * 融合（dissolve）：把多个带洞部件 / 环的并集做成互不重叠的部件列表（重叠处合并、
 * 被其它部件盖住的洞自动填实、仍露空的洞保留）。
 */
export function dissolveBuffers(
  inputs: readonly BufferRingInput[],
  options?: BufferOptions,
): BufferPolygon[] {
  if (!Array.isArray(inputs) || inputs.length === 0) {
    throw new Error('BufferAnalysis.dissolveBuffers: inputs 不能为空');
  }
  const maxCells = resolveMaxCells(options?.maxCells);
  const cell = resolveCell(options?.cellSizeM, DEFAULT_CELL_M * 16);
  // 标架原点：全部输入顶点的均值
  let count = 0;
  let sumLon = 0;
  let sumLat = 0;
  for (const input of inputs) {
    const rings: readonly (readonly (readonly [number, number])[])[] =
      Array.isArray(input) ? [input] : [input.outer, ...(input.holes ?? [])];
    for (const ring of rings) {
      for (const p of ring) {
        assertFinitePoint(p, 'inputs');
        sumLon += p[0];
        sumLat += p[1];
        count++;
      }
    }
  }
  if (count === 0) {
    throw new Error('BufferAnalysis.dissolveBuffers: 输入没有任何顶点');
  }
  const lon0 = sumLon / count;
  const lat0 = sumLat / count;
  const basis = basisAt(lon0, lat0);
  const parts: { outer: Pt2[]; holes: Pt2[][] }[] = [];
  for (const input of inputs) parts.push(...toEnuParts(input, basis, 0.25 * cell));
  if (parts.length === 0) return [];
  const f = makeFrame(lon0, lat0, bboxOf(parts.map((p) => p.outer)), 0, cell, maxCells);
  const rings = rasterize(makeUnionSdf(parts, 0), f);
  return finishParts(rings, f, 0.25 * f.cell, f.cell * f.cell * MIN_RING_AREA_FACTOR);
}

/** 两个缓冲区的并集（等价于 `dissolveBuffers([a, b])`）。 */
export function unionBuffered(
  a: BufferRingInput,
  b: BufferRingInput,
  options?: BufferOptions,
): BufferPolygon[] {
  return dissolveBuffers([a, b], options);
}

/** 环的局部切平面面积（m²，鞋带公式；不含洞，带洞面积用 {@link BufferPolygon.areaM2}）。 */
export function ringAreaM2(ring: readonly (readonly [number, number])[]): number {
  const clean = cleanRing(ring, 'ring');
  if (clean.length < 3) return 0;
  const basis = basisAt(clean[0][0], clean[0][1]);
  return Math.abs(signedArea(clean.map(([lon, lat]) => toEnu(basis, lon, lat))));
}
