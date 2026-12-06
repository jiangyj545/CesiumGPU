import { Cartesian3 } from '../math/Cartesian3';
import { Matrix4 } from '../math/Matrix4';
import { Transforms } from '../math/Transforms';
import {
  CLAMP_MAX_POLYGON_SAMPLES,
  CLAMP_MAX_TRIANGLES,
  CLAMP_MIN_TRIANGLE_METRES,
  CLAMP_TIME_BUDGET_MS,
  CLAMP_TIME_CHECK_INTERVAL,
  CLAMP_TRIANGLE_DEVIATION_METRES,
  CLAMP_TRIANGLE_MAX_ROUNDS,
  radialHeightMetres,
} from '../math/GeodeticHeight';
import { Measure } from '../analysis/Measure';
import { GeometryPipeline } from './GeometryPipeline';
import type { InterleavedGeometryBuffers } from './GeometryPipeline';

export interface PolygonGeometryOptions {
  /**
   * Height above the surface, in normalized units (Earth radius = 1).
   * Vertices are placed at radius `1 + height` along their radial direction;
   * with the default 0 the polygon lies on the sphere surface.
   * Ignored when {@link heightReference} is `'clampToGround'`.
   */
  height?: number;
  /**
   * Inner rings (holes), each in normalized ECEF, inside the outer ring.
   * Default: none.
   */
  holes?: Cartesian3[][];
  /**
   * Vertex height mode.
   * - `'none'` (default): vertices sit at the flat `1 + height` shell.
   * - `'clampToGround'`: every ring vertex (outer ring and holes) is snapped
   *   onto the terrain surface before triangulation, and so is every midpoint
   *   introduced by {@link maxEdgeLength}. 注意：贴地的只有顶点——顶点之间的
   *   三角形内部仍是平面片。2026-11-28 起最长边细分之后再按地形起伏做**探针偏差
   *   驱动的细分**（`_refineByClampDeviation`）：三角形的质心与三条边中点共 4 个探针
   *   （各贴地采样）处，地形高程与平面片高度之差任一超过 `CLAMP_TRIANGLE_DEVIATION_METRES`
   *   （1 米，低于地表图元深度偏置的 1.5 米——平面片落后地形更多就会被地形盖出空洞）就
   *   一分为四，直到各探针都在阈值内或三角形地面尺寸小于 `CLAMP_MIN_TRIANGLE_METRES`
   *   （60 米，约地形网格格距的一半——三个顶点落在同一个地形三角形里的平面片与地形共面）；
   *   细分按层推进（每轮每个红叶子只切一刀），预算 / 时间用完时各处粗细一致。整个建几何
   *   期间采样器最多调用 `CLAMP_MAX_POLYGON_SAMPLES`（60000）次（记忆化，同一点只采一次）。
   *   平地采样器下一个三角形都不加。阈值与下限可用 {@link clampDeviationMetres} /
   *   {@link clampMinTriangleMetres} 覆盖。
   *
   * Requires {@link sampleHeight}; without it this behaves as `'none'`.
   */
  heightReference?: 'none' | 'clampToGround';
  /**
   * 逐顶点保留各自的半径（Cesium `perPositionHeight` 语义，2026-12-06）：多边形跟随
   * 各顶点自身携带的高度，而不是被放回 `1 + height` 的平壳；{@link height} 被忽略。
   * 缺省 `false`（旧契约不变：非贴地多边形的顶点一律落在 `1 + height` 球面上）。
   *
   * 用途：顶点本来就在真椭球面上（`Cartesian3.fromDegrees` / `clampToEllipsoid` /
   * 地形拾取的结果）的多边形。缺省契约下这些顶点会被抬到半径 `1 + height`——在
   * 纬度 30.5° 处比真椭球面高约 5.5 km，从斜视机位看整片面悬在地表上空
   * （2026-12-05 第四轮独立检查在 119 页实证）。开启后面贴回顶点所在的真椭球面；
   * 实体多边形（`entity.polygon`）的输出顶点贴着地表时，EntityVisualizer 会自动
   * 开 `groundDepthBias` 压住与影像壳的深度冲突。
   *
   * 最长边细分的中点半径 = 两端半径的平均值（两端半径可以不同）。
   * `heightReference: 'clampToGround'` 且有采样器时本项被忽略（顶点贴地形优先）。
   */
  perPositionHeight?: boolean;
  /**
   * Terrain height sampler `(lonDeg, latDeg) => heightMetres`, typically
   * bound to `globe.terrainLayer.sampleHeight` by the caller. The geometry
   * module never imports the terrain stack — the callback keeps layering
   * clean. Required by `heightReference: 'clampToGround'`.
   */
  sampleHeight?: (lon: number, lat: number) => number;
  /**
   * 三角形的**最长边上限**（米）。不写时的缺省值随模式而定：
   * - 默认模式：50000（50 公里，对应的弦高约 49 米）；
   * - 贴地模式（{@link heightReference} 为 `'clampToGround'` 且给了
   *   {@link sampleHeight}）：按多边形的大小自适应，5–50 公里，即
   *   `min(50000, max(5000, L / 48))`，L 为外环与所有洞的顶点在首顶点东—北平面
   *   上的包围盒对角线（米）。贴地的只有顶点，顶点之间的三角形内部仍是平面片；
   *   50 公里的大平面片会整片沉在起伏的地形下面，内部采样要足够密才跟得住地形
   *   起伏；面很大时再按比例放粗，免得切出几十万个三角形（贴地多边形会随地形
   *   流送反复重建）。
   *
   * 写了就以写的为准，两个模式一样处理：有限正数 = 上限；`0`、负数、
   * `Infinity`、`NaN` = 关闭（输出与不细分时逐位相同；贴地模式也不会被缺省值
   * 覆盖）。
   *
   * earcut 只在环顶点之间连边，长边的弦会沉到球面下（弦高 = R·(1 − cos(θ/2))：
   * 边长 100 / 200 / 300 公里分别低 196 / 785 / 1764 米），大平面的面心整片被
   * 地表深度遮挡。开启后对 earcut 输出的三角形做「最长边中点细分」：任一边
   * 超过上限 → 在三条边的中点处一分为四，递归到所有边都不超过上限。相邻
   * 三角形公共边上的中点是同一个顶点，邻居按需补切，结果没有 T 形接缝。
   *
   * 新顶点 = 两端径向单位向量 slerp 的中点方向 × 两端半径的平均值（贴地模式
   * 下再贴地形），法线 = 径向，uv = 两端 uv 的平均；环顶点原样保留。
   */
  maxEdgeLength?: number;
  /**
   * 贴地模式下质心偏差细分的**墙钟时间上限**（毫秒），缺省 `CLAMP_TIME_BUDGET_MS`（80，
   * `src/math/GeodeticHeight.ts`）。进入细分时开始计时，之后每做一次红判定 / 探针前
   * 检查已用时间（每 64 次读一次时钟），达到上限就按「不细分」处理——剩余叶三角形保持，
   * 采样预算的计数逻辑不变，谁先到谁停。与机器速度 / 采样器单次成本解耦靠它：采样预算
   * 只管最坏采样次数。`Infinity` 关闭（测试用它保证确定性）；`0` = 不做质心偏差细分
   * （输出与只做最长边细分时逐位相同）；`NaN` 视同关闭。只在 `'clampToGround'` 且有
   * 采样器时生效。
   */
  clampTimeBudgetMs?: number;
  /**
   * 贴地模式下探针偏差细分的**偏差阈值**（米），缺省 `CLAMP_TRIANGLE_DEVIATION_METRES`
   * （`src/math/GeodeticHeight.ts`）。三角形 4 个探针（质心 + 三条边中点）处地形高程与
   * 平面片高度之差任一超过它就一分为四。阈值应低于地表图元深度偏置盖得住的量
   * （`GROUND_DEPTH_BIAS_MIN_METRES`，`src/scene/groundDepthBias.ts`）：平面片比地形低的
   * 部分只有不超过偏置才赢得过深度测试，超过就是地形从面里「戳出来」的空洞。
   * 与折线的 `clampDeviationMetres` 同名同义。`Infinity` / `NaN` = 永不超阈 = 关闭探针
   * 偏差细分；`0` / 负数 = 只要偏差非零就细分（仍受尺寸下限 / 预算 / 时间约束）。
   * 只在 `'clampToGround'` 且有采样器时生效。
   */
  clampDeviationMetres?: number;
  /**
   * 贴地模式下探针偏差细分的**三角形地面尺寸下限**（米），缺省
   * `CLAMP_MIN_TRIANGLE_METRES`（`src/math/GeodeticHeight.ts`）：最长边的地面长度不超过
   * 它的三角形不再细分。与折线的 `clampMinSegmentMetres` 同名同义。`0` / 负数 = 不设
   * 下限（只受递归轮数 / 预算 / 时间约束）。只在 `'clampToGround'` 且有采样器时生效。
   */
  clampMinTriangleMetres?: number;
}

// ── Earcut (self-contained 2D triangulation, classic algorithm) ──────────────

/** Doubly-linked polygon vertex used by the ear-clipping triangulation. */
class EarNode {
  readonly i: number;   // Vertex index in the flattened coordinate array.
  readonly x: number;
  readonly y: number;
  steiner = false;
  prev: EarNode;
  next: EarNode;

  constructor(i: number, x: number, y: number) {
    this.i = i;
    this.x = x;
    this.y = y;
    this.prev = this;
    this.next = this;
  }
}

/** Twice the signed area of triangle (p, q, r) (earcut convention). */
function area(p: EarNode, q: EarNode, r: EarNode): number {
  return (q.y - p.y) * (r.x - q.x) - (q.x - p.x) * (r.y - q.y);
}

function sign(num: number): number {
  return num > 0 ? 1 : num < 0 ? -1 : 0;
}

function equals(p1: EarNode, p2: EarNode): boolean {
  return p1.x === p2.x && p1.y === p2.y;
}

function onSegment(p: EarNode, q: EarNode, r: EarNode): boolean {
  return (
    q.x <= Math.max(p.x, r.x) && q.x >= Math.min(p.x, r.x) &&
    q.y <= Math.max(p.y, r.y) && q.y >= Math.min(p.y, r.y)
  );
}

/** Whether segments (p1,q1) and (p2,q2) intersect. */
function intersects(p1: EarNode, q1: EarNode, p2: EarNode, q2: EarNode): boolean {
  const o1 = sign(area(p1, q1, p2));
  const o2 = sign(area(p1, q1, q2));
  const o3 = sign(area(p2, q2, p1));
  const o4 = sign(area(p2, q2, q1));

  if (o1 !== o2 && o3 !== o4) return true;

  if (o1 === 0 && onSegment(p1, p2, q1)) return true;
  if (o2 === 0 && onSegment(p1, q2, q1)) return true;
  if (o3 === 0 && onSegment(p2, p1, q2)) return true;
  if (o4 === 0 && onSegment(p2, q1, q2)) return true;
  return false;
}

/** Whether any polygon edge intersects segment (a,b). */
function intersectsPolygon(a: EarNode, b: EarNode): boolean {
  let p = a;
  do {
    if (
      p.i !== a.i && p.next.i !== a.i && p.i !== b.i && p.next.i !== b.i &&
      intersects(p, p.next, a, b)
    ) {
      return true;
    }
    p = p.next;
  } while (p !== a);
  return false;
}

/** Whether point b is locally inside the polygon at vertex a. */
function locallyInside(a: EarNode, b: EarNode): boolean {
  return area(a.prev, a, a.next) < 0
    ? area(a, b, a.next) >= 0 && area(a, a.prev, b) >= 0
    : area(a, b, a.prev) < 0 || area(a, a.next, b) < 0;
}

/** Whether the midpoint of segment (a,b) is inside the polygon (ray casting). */
function middleInside(a: EarNode, b: EarNode): boolean {
  let p = a;
  let inside = false;
  const px = (a.x + b.x) / 2;
  const py = (a.y + b.y) / 2;

  do {
    if (
      (p.y > py) !== (p.next.y > py) && p.next.y !== p.y &&
      px < ((p.next.x - p.x) * (py - p.y)) / (p.next.y - p.y) + p.x
    ) {
      inside = !inside;
    }
    p = p.next;
  } while (p !== a);

  return inside;
}

/** Whether (a,b) is a valid internal diagonal for splitting the polygon. */
function isValidDiagonal(a: EarNode, b: EarNode): boolean {
  return (
    a.next.i !== b.i && a.prev.i !== b.i && !intersectsPolygon(a, b) &&
    ((locallyInside(a, b) && locallyInside(b, a) && middleInside(a, b) &&
      (area(a.prev, a, b.prev) !== 0 || area(a, b.prev, b) !== 0)) ||
      (equals(a, b) && area(a.prev, a, a.next) > 0 && area(b.prev, b, b.next) > 0))
  );
}

/** Whether point p lies inside triangle (a,b,c). */
function pointInTriangle(
  ax: number, ay: number,
  bx: number, by: number,
  cx: number, cy: number,
  px: number, py: number
): boolean {
  return (
    (cx - px) * (ay - py) >= (ax - px) * (cy - py) &&
    (ax - px) * (by - py) >= (bx - px) * (ay - py) &&
    (bx - px) * (cy - py) >= (cx - px) * (by - py)
  );
}

function insertNode(i: number, x: number, y: number, last: EarNode | undefined): EarNode {
  const p = new EarNode(i, x, y);
  if (!last) {
    p.prev = p;
    p.next = p;
  } else {
    p.next = last.next;
    p.prev = last;
    last.next.prev = p;
    last.next = p;
  }
  return p;
}

function removeNode(p: EarNode): void {
  p.next.prev = p.prev;
  p.prev.next = p.next;
}

/** Shoelace signed area of ring [start, end) (positive => CCW). */
function signedArea(data: number[], start: number, end: number, dim: number): number {
  let sum = 0;
  let j = end - dim;
  for (let i = start; i < end; i += dim) {
    sum += (data[j] - data[i]) * (data[i + 1] + data[j + 1]);
    j = i;
  }
  return sum;
}

/** Build a circular linked list for ring [start, end), forcing outer CCW / hole CW winding. */
function linkedList(data: number[], start: number, end: number, dim: number, clockwise: boolean): EarNode | undefined {
  let last: EarNode | undefined;

  if (clockwise === signedArea(data, start, end, dim) > 0) {
    for (let i = start; i < end; i += dim) last = insertNode(i, data[i], data[i + 1], last);
  } else {
    for (let i = end - dim; i >= start; i -= dim) last = insertNode(i, data[i], data[i + 1], last);
  }

  if (last && equals(last, last.next)) {
    removeNode(last);
    last = last.next;
  }
  return last;
}

/** Remove collinear/duplicate points; returns the new list tail. */
function filterPoints(start: EarNode | null, end?: EarNode | null): EarNode | null {
  if (!start) return start;
  let endNode: EarNode = end ?? start;

  let p: EarNode = start;
  let again: boolean;
  do {
    again = false;
    if (!p.steiner && (equals(p, p.next) || area(p.prev, p, p.next) === 0)) {
      removeNode(p);
      p = endNode = p.prev;
      if (p === p.next) break;
      again = true;
    } else {
      p = p.next;
    }
  } while (again || p !== endNode);

  return endNode;
}

/** Whether the triangle (prev, ear, next) contains no other polygon vertex. */
function isEar(ear: EarNode): boolean {
  const a = ear.prev;
  const b = ear;
  const c = ear.next;

  if (area(a, b, c) >= 0) return false; // Reflex, can't be an ear.

  let p = ear.next.next;
  while (p !== ear.prev) {
    if (
      pointInTriangle(a.x, a.y, b.x, b.y, c.x, c.y, p.x, p.y) &&
      area(p.prev, p, p.next) >= 0
    ) {
      return false;
    }
    p = p.next;
  }
  return true;
}

function cureLocalIntersections(start: EarNode | null, triangles: number[], dim: number): EarNode | null {
  if (!start) return start;
  let p: EarNode = start;
  do {
    const a = p.prev;
    const b = p.next.next;

    if (!equals(a, b) && intersects(a, p, p.next, b) && locallyInside(a, b) && locallyInside(b, a)) {
      triangles.push(a.i / dim);
      triangles.push(p.i / dim);
      triangles.push(b.i / dim);

      removeNode(p);
      removeNode(p.next);

      p = start = b;
    }
    p = p.next;
  } while (p !== start);

  return filterPoints(p);
}

function splitEarcut(start: EarNode, triangles: number[], dim: number): void {
  let a: EarNode = start;
  do {
    let b: EarNode = a.next.next;
    while (b !== a.prev) {
      if (a.i !== b.i && isValidDiagonal(a, b)) {
        const c = splitPolygon(a, b);

        const aFiltered = filterPoints(a, a.next);
        const cFiltered = filterPoints(c, c.next);

        earcutLinked(aFiltered, triangles, dim);
        earcutLinked(cFiltered, triangles, dim);
        return;
      }
      b = b.next;
    }
    a = a.next;
  } while (a !== start);
}

function earcutLinked(ear: EarNode | null, triangles: number[], dim: number, pass: number = 0): void {
  if (!ear) return;

  let stop: EarNode = ear;
  let current: EarNode | null = ear;

  while (current && current.prev !== current.next) {
    const prev: EarNode = current.prev;
    const next: EarNode = current.next;

    if (isEar(current)) {
      triangles.push(prev.i / dim);
      triangles.push(current.i / dim);
      triangles.push(next.i / dim);

      removeNode(current);

      // Skipping the next vertex leads to fewer sliver triangles.
      current = next.next;
      stop = next.next;
      continue;
    }

    current = current.next;

    if (current === stop) {
      if (pass === 0) {
        earcutLinked(filterPoints(current), triangles, dim, 1);
      } else if (pass === 1) {
        const cured = cureLocalIntersections(filterPoints(current), triangles, dim);
        earcutLinked(cured, triangles, dim, 2);
      } else if (pass === 2) {
        splitEarcut(current, triangles, dim);
      }
      break;
    }
  }
}

function getLeftmost(start: EarNode): EarNode {
  let p = start;
  let leftmost = start;
  do {
    if (p.x < leftmost.x || (p.x === leftmost.x && p.y < leftmost.y)) leftmost = p;
    p = p.next;
  } while (p !== start);
  return leftmost;
}

function compareX(a: EarNode, b: EarNode): number {
  return a.x - b.x;
}

/** Bridge a hole into the outer ring via its leftmost vertex. */
function eliminateHole(hole: EarNode, outerNode: EarNode): EarNode {
  const bridge = findHoleBridge(hole, outerNode);
  if (!bridge) return outerNode;

  const bridgeReverse = splitPolygon(bridge, hole);
  const filteredBridge = filterPoints(bridge, bridgeReverse.next);
  return filterPoints(bridgeReverse, filteredBridge ? filteredBridge.next : undefined) ?? outerNode;
}

/** Insert a bridge between a and b, linking the two polygon halves; returns the new half's head. */
function splitPolygon(a: EarNode, b: EarNode): EarNode {
  const a2 = new EarNode(a.i, a.x, a.y);
  const b2 = new EarNode(b.i, b.x, b.y);
  const an = a.next;
  const bp = b.prev;

  a.next = b;
  b.prev = a;

  a2.next = an;
  an.prev = a2;

  b2.next = a2;
  a2.prev = b2;

  bp.next = b2;
  b2.prev = bp;

  return b2;
}

function findHoleBridge(hole: EarNode, outerNode: EarNode): EarNode | null {
  let p = outerNode;
  const hx = hole.x;
  const hy = hole.y;
  let qx = -Infinity;
  let m: EarNode | undefined;

  do {
    if (hy <= p.y && hy >= p.next.y && p.next.y !== p.y) {
      const x = p.x + ((hy - p.y) * (p.next.x - p.x)) / (p.next.y - p.y);
      if (x <= hx && x > qx) {
        qx = x;
        if (x === hx) {
          if (hy === p.y) return p;
          if (hy === p.next.y) return p.next;
        }
        m = p.x < p.next.x ? p : p.next;
      }
    }
    p = p.next;
  } while (p !== outerNode);

  if (!m) return null;

  if (hx === qx) return m.prev;

  const stop = m;
  const mx = m.x;
  const my = m.y;
  let tanMin = Infinity;

  p = m.next;
  while (p !== stop) {
    if (
      hx >= p.x && p.x >= mx && hx !== p.x &&
      pointInTriangle(hy < my ? hx : qx, hy, mx, my, hy < my ? qx : hx, hy, p.x, p.y)
    ) {
      const tan = Math.abs(hy - p.y) / (hx - p.x);
      if ((tan < tanMin || (tan === tanMin && p.x > m.x)) && locallyInside(p, hole)) {
        m = p;
        tanMin = tan;
      }
    }
    p = p.next;
  }
  return m;
}

function eliminateHoles(data: number[], holeIndices: number[], outerNode: EarNode, dim: number): EarNode {
  const queue: EarNode[] = [];
  const len = holeIndices.length;

  for (let i = 0; i < len; i++) {
    const start = holeIndices[i] * dim;
    const end = i < len - 1 ? holeIndices[i + 1] * dim : data.length;
    const list = linkedList(data, start, end, dim, false);
    if (list) {
      if (list === list.next) list.steiner = true;
      queue.push(getLeftmost(list));
    }
  }

  queue.sort(compareX);

  let outer = outerNode;
  for (let i = 0; i < queue.length; i++) {
    outer = eliminateHole(queue[i], outer);
  }
  return outer;
}

/**
 * Triangulate a 2D polygon (with optional holes) using the classic earcut
 * algorithm. Returns a flat triangle index list into the flattened vertex
 * array. Output triangles are CCW in the input coordinate system.
 *
 * @param coords      - flattened vertex coordinates (x, y at stride `dim`)
 * @param holeIndices - vertex index where each hole ring starts
 * @param dim         - floats per vertex in `coords` (default 2)
 */
export function earcut2D(coords: number[], holeIndices?: number[], dim: number = 2): Uint32Array {
  const hasHoles = !!holeIndices && holeIndices.length > 0;
  const outerLen = hasHoles ? (holeIndices as number[])[0] * dim : coords.length;

  const outerNode = linkedList(coords, 0, outerLen, dim, true);
  const triangles: number[] = [];

  if (!outerNode || outerNode.next === outerNode.prev) {
    return new Uint32Array(0);
  }

  let ear: EarNode = outerNode;
  if (hasHoles) {
    ear = eliminateHoles(coords, holeIndices as number[], ear, dim);
  }

  earcutLinked(ear, triangles, dim);

  return new Uint32Array(triangles);
}

// ── 最长边中点细分（PolygonGeometryOptions.maxEdgeLength）────────────────────

/** 默认模式下 `maxEdgeLength` 的缺省值（米）：三角形最长边 50 公里，对应的弦高约 49 米。 */
const DEFAULT_MAX_EDGE_LENGTH = 50_000;
/**
 * 贴地模式（`heightReference: 'clampToGround'` 且有采样器）下 `maxEdgeLength` 的
 * 缺省值随多边形的大小自适应（米），算法见 {@link clampedMaxEdgeLength}：
 *
 *     min(50000, max(5000, L / 48))     L = 输入环顶点在首顶点东—北平面上的包围盒对角线（米）
 *
 * - 下限（本常量，5000）：贴地的只有顶点，顶点之间的三角形内部仍是平面片；50
 *   公里的大平面片会整片沉在起伏的地形下面（14 页真实地形实测：约 57×44 公里
 *   的贴地多边形，按 50 公里切只看得见约 35%，按 5 公里切约 55%；再细收益很小，
 *   按 1 公里切也只到约 56%）。对角线 ≤ 240 公里的面取这个值。
 * - 除数（{@link CLAMPED_EDGE_DIVISOR}，48）：面越大缺省越粗。固定 5 公里时
 *   三角形数随面积没有上限（1000 公里见方约 52 万个），而地形流送期间贴地多
 *   边形会反复重建、每个新中点都要采一次地形。earcut 三角形的每条边都连着两个
 *   环顶点，其弦长不超过包围盒对角线的量级，所以最长边二分细分的深度
 *   = ceil(log2(48 × 最长边 / L)) ≤ 6：每个 earcut 三角形红细分至多 4^6 = 4096
 *   个叶三角形，总数随 earcut 三角形数（即环顶点数）线性增长，不随面积爆炸；
 *   同样 1000 公里见方的面只有 8192 个。取包围盒对角线而不是相邻顶点的最长
 *   弦，是为了与环的顶点密度无关：按 2° 加密过的省界相邻边只有约 200 公里，
 *   大面会落回 5000 下限，然后在内部的长对角线上切出几十万个三角形。
 * - 上限（{@link DEFAULT_MAX_EDGE_LENGTH}，50000）：对角线 ≥ 2400 公里的面与
 *   默认模式相同，再粗也不超过 50 公里。
 *
 * 仍可能触顶 {@link MAX_DENSIFIED_TRIANGLE_COUNT} 的情形：环顶点很多时（最坏
 * 情况每个 earcut 三角形都切到深度 6，约 250 个环顶点就让 4096 × 三角形数
 * 到 100 万），或跨越大半个地球、内部对角线远大于东—北范围的面（深度超过 6）。
 */
const CLAMPED_MIN_MAX_EDGE_LENGTH = 5_000;
/** 贴地模式缺省上限的除数：缺省最长边 = 包围盒对角线 / 48（理由见上一个常量）。 */
const CLAMPED_EDGE_DIVISOR = 48;
/**
 * 最长边中点细分的递归深度上限。每细分一层边长减半，深度 16 对应
 * 「边长 / 上限 > 65536」的极端输入；单靠它挡不住内存爆掉（4^16 个三角形），
 * 真正的规模兜底是 {@link MAX_DENSIFIED_TRIANGLE_COUNT}。
 */
const MAX_EDGE_SUBDIVISION_DEPTH = 16;
/**
 * 细分产生的叶三角形总数上限（安全阀）。默认模式（上限 50 公里）下整个地球
 * 表面铺满约需 47 万个三角形，100 万留了一倍余量，正常数据碰不到。贴地模式的
 * 缺省上限随面的大小在 5–50 公里之间（见 {@link clampedMaxEdgeLength}），顶点很多
 * 的环（几百个顶点）仍可能触顶：触顶后剩余三角形不再细分（贴地模式下会沉在
 * 地形下面），并 console.warn 一次。而把米制坐标误当归一化坐标传入时，单边就
 * 超限约 640 万倍，没有这个上限会直接把内存耗尽。
 */
const MAX_DENSIFIED_TRIANGLE_COUNT = 1_000_000;
/**
 * 中点缓存键的进位：顶点索引 < 2^26（约 6700 万）时
 * `lo * MIDPOINT_KEY_STRIDE + hi` 不碰撞。有总量上限兜底，索引远到不了这里。
 */
const MIDPOINT_KEY_STRIDE = 1 << 26;
/**
 * 「判过不红的叶三角形」缓存键的进制（= 2¹⁷）：三个顶点下标都小于它时
 * `a·进制² + b·进制 + c` < 2⁵¹，是精确的 f64 整数。细分后的顶点数受
 * {@link MAX_DENSIFIED_TRIANGLE_COUNT} / `CLAMP_MAX_TRIANGLES` 约束，远到不了这里。
 */
const TRIANGLE_KEY_LIMIT = 1 << 17;

/**
 * 解析 `maxEdgeLength`：缺省（`undefined`）取调用方按模式传入的默认值
 * （默认模式 {@link DEFAULT_MAX_EDGE_LENGTH}，贴地模式
 * {@link clampedMaxEdgeLength}）；有限正数原样使用（米）；0、负数、`Infinity`、
 * `NaN` 一律视为关闭（返回 0）——显式关闭不会被贴地模式的默认值覆盖。
 */
function resolveMaxEdgeLength(
  value: number | undefined,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  return Number.isFinite(value) && value > 0 ? value : 0;
}

// ── 建几何期间的采样器：记忆化 + 采样次数预算（2026-11-28）────────────────────

/**
 * 贴地多边形建几何期间的采样器包装（{@link createClampSampleBudget}）。
 *
 * 大白话：建一个贴地多边形要向地形「问高度」很多次（环顶点、最长边细分的中点、
 * 质心偏差细分的质心与切点）。每次问都有代价，所以（1）同一个点问过一次就记住，
 * （2）总共最多问 `limit` 次——超了就停止细分，剩下的三角形保持原样。
 *
 * 术语：记忆化（memoization）= 按量化后的经纬度缓存采样结果；预算（budget）=
 * 采样器实际调用次数的上限，缓存命中不计。
 */
export interface ClampSampleBudget {
  /** 包装后的采样器（传给 `Measure.clampToTerrain` 等）：先查缓存，未命中才调原采样器并计数。 */
  readonly sample: (lon: number, lat: number) => number;
  /** 采样器实际调用次数（缓存命中不计）。 */
  callCount(): number;
  /** 剩余可调用次数（≥ 0）。 */
  remaining(): number;
  /** 预算已用完（剩余 0）：细分判定此后一律不再采样。 */
  exhausted(): boolean;
}

/** 记忆化的经纬度量化步长（度）：1e-7° ≈ 1.1 厘米，远小于任何地形特征。 */
const CLAMP_SAMPLE_QUANTUM_DEG = 1e-7;
/**
 * 一次红判定最多消耗的采样次数：4 个探针（质心 + 三条边中点）+ 最多 3 个切点。红判定
 * 要求剩余预算不少于它，预算耗尽那一刻正在切分的三角形才不会把调用次数顶过上限
 * （实际上三个边中点探针就是切点的位置，切点经记忆化缓存命中，通常只花 4 次）。
 */
const CLAMP_SAMPLES_PER_RED_CHECK = 7;

/**
 * 给地形采样器套上记忆化与采样次数预算。缓存按量化后的经纬度两级数值 Map
 * （外层经度、内层纬度），不拼字符串键——采样器本身已是微秒级，缓存查找不能更贵。
 * 预算只计数不拦截：拦截由细分判定按 {@link ClampSampleBudget.remaining} 自己做
 * （最长边细分沿用它自己的安全阀，不受此预算限制）。
 *
 * @param sample - 原地形采样器（度 → 米）
 * @param limit  - 采样器调用上限（次）
 */
export function createClampSampleBudget(
  sample: (lon: number, lat: number) => number,
  limit: number,
): ClampSampleBudget {
  const memo = new Map<number, Map<number, number>>();
  let calls = 0;
  return {
    sample(lon: number, lat: number): number {
      const qLon = Math.round((lon + 180) / CLAMP_SAMPLE_QUANTUM_DEG);
      const qLat = Math.round((lat + 90) / CLAMP_SAMPLE_QUANTUM_DEG);
      let byLat = memo.get(qLon);
      if (byLat === undefined) {
        byLat = new Map<number, number>();
        memo.set(qLon, byLat);
      }
      const cached = byLat.get(qLat);
      if (cached !== undefined) {
        return cached;
      }
      calls++;
      const height = sample(lon, lat);
      byLat.set(qLat, height);
      return height;
    },
    callCount: (): number => calls,
    remaining: (): number => Math.max(0, limit - calls),
    exhausted: (): boolean => calls >= limit,
  };
}

/**
 * 贴地模式下 `maxEdgeLength` 的缺省值（米）：
 *
 *     min(50000, max(5000, L / 48))
 *
 * L = **输入的（未贴地的）**外环与所有洞的顶点在首顶点东—北平面上的包围盒对角线
 * hypot(东西范围, 南北范围)，单位米。三个数各管什么见
 * {@link CLAMPED_MIN_MAX_EDGE_LENGTH} 的说明。
 *
 * 按输入坐标算、不用贴地后的坐标：贴地只沿径向（椭球法线）移动顶点，这样缺省值
 * 不随地形流送变化——地形更新触发的重建只改顶点高度、不改拓扑。包围盒无意义
 * （输入含 NaN / ∞）时退回默认模式的 50000。
 */
function clampedMaxEdgeLength(
  positions: Cartesian3[],
  holes: Cartesian3[][],
): number {
  const inverse = Matrix4.inverse(
    Transforms.eastNorthUpToFixedFrame(positions[0]),
    new Matrix4(),
  );
  const inv = inverse.values;
  let eastMin = Infinity, eastMax = -Infinity;
  let northMin = Infinity, northMax = -Infinity;
  for (const ring of [positions, ...holes]) {
    for (const p of ring) {
      const east = inv[0] * p.x + inv[4] * p.y + inv[8] * p.z + inv[12];
      const north = inv[1] * p.x + inv[5] * p.y + inv[9] * p.z + inv[13];
      eastMin = Math.min(eastMin, east);
      eastMax = Math.max(eastMax, east);
      northMin = Math.min(northMin, north);
      northMax = Math.max(northMax, north);
    }
  }
  const diagonal =
    Math.hypot(eastMax - eastMin, northMax - northMin) * Measure.EARTH_SCALE;
  if (!Number.isFinite(diagonal)) {
    return DEFAULT_MAX_EDGE_LENGTH;
  }
  return Math.min(
    DEFAULT_MAX_EDGE_LENGTH,
    Math.max(CLAMPED_MIN_MAX_EDGE_LENGTH, diagonal / CLAMPED_EDGE_DIVISOR),
  );
}

/**
 * 两顶点连线的「球面弧中点」：径向单位向量 slerp 的 t = 0.5 方向 × 两端半径的
 * 平均值。单位向量的 slerp 中点就是 normalize(ua + ub)，与「近似对跖时退化
 * 为 lerp 后归一化」是同一个向量；两端严格对跖时和为零向量，取垂直于 ua 的
 * 任一单位方向（对跖两点间任一大圆弧的中点），避免除零产生 NaN。
 * 零长度端点沿用环顶点的退化守卫方向 (0, 0, 1)。
 */
function arcMidpoint(
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
): Cartesian3 {
  const ra = Math.sqrt(ax * ax + ay * ay + az * az);
  const rb = Math.sqrt(bx * bx + by * by + bz * bz);
  const uax = ra > 1e-15 ? ax / ra : 0;
  const uay = ra > 1e-15 ? ay / ra : 0;
  const uaz = ra > 1e-15 ? az / ra : 1;
  const ubx = rb > 1e-15 ? bx / rb : 0;
  const uby = rb > 1e-15 ? by / rb : 0;
  const ubz = rb > 1e-15 ? bz / rb : 1;

  let mx = uax + ubx;
  let my = uay + uby;
  let mz = uaz + ubz;
  let len = Math.sqrt(mx * mx + my * my + mz * mz);
  if (len < 1e-12) {
    // 严格对跖：叉乘与 ua 最不平行的坐标轴，得到垂直于 ua 的单位方向。
    const absX = Math.abs(uax);
    const absY = Math.abs(uay);
    const absZ = Math.abs(uaz);
    if (absX <= absY && absX <= absZ) {
      mx = 0; my = uaz; mz = -uay;
    } else if (absY <= absZ) {
      mx = -uaz; my = 0; mz = uax;
    } else {
      mx = uay; my = -uax; mz = 0;
    }
    len = Math.sqrt(mx * mx + my * my + mz * mz);
  }
  const k = (ra + rb) / 2 / len;
  return new Cartesian3(mx * k, my * k, mz * k);
}

/**
 * 细分阶段的顶点属性暂存：全部双精度（边长判定与中点插值需要 f64），环顶点在
 * 前、细分中点追加在后，下标即输出顶点索引；最后一次性落成 f32——直接写 f32
 * 与经 f64 中转再落 f32 的舍入结果逐位相同，所以关闭细分时输出不变。
 */
interface SurfaceVertexAttributes {
  readonly x: number[];
  readonly y: number[];
  readonly z: number[];
  readonly nx: number[];
  readonly ny: number[];
  readonly nz: number[];
  readonly u: number[];
  readonly v: number[];
}

/**
 * 球面朝向校正：earcut 在首顶点的局部东—北平面上三角化，三角形在那里是逆时针
 * 的；但离首顶点超过 90° 的部分投影折了回来，那里的三角形放回球面后几何法向
 * 可能翻到球内——这类三角形会被背面剔除，画面上是斜缝 / 空洞，而且最长边细分
 * 会把 1 个翻转向的三角形放大成 4^深度 个后代。这里在**最终索引表**上逐个
 * 三角形检查 `cross(b − a, c − a) · (a + b + c)`，小于 0 就对调 b、c 使其朝外；
 * 等于 0 的退化三角形不动。
 *
 * - 只改绕序：不改顶点、不改边的邻接关系，网格连续性（T 形接缝）不受影响；
 *   顶点数、索引数、三角形数都不变。
 * - 位置按 f32 取值（{@link Math.fround}），与最终顶点缓冲、光栅化器看到的一致。
 * - 细分与关闭两条路都过。没有需要翻转的三角形时原样返回输入数组，所以没有
 *   朝内三角形的形状输出逐位不变。
 */
function fixSphericalWinding(
  verts: SurfaceVertexAttributes,
  indices: Uint32Array,
): Uint32Array {
  let fixed: Uint32Array | null = null;
  for (let t = 0; t + 2 < indices.length; t += 3) {
    const ia = indices[t];
    const ib = indices[t + 1];
    const ic = indices[t + 2];
    const ax = Math.fround(verts.x[ia]);
    const ay = Math.fround(verts.y[ia]);
    const az = Math.fround(verts.z[ia]);
    const bx = Math.fround(verts.x[ib]);
    const by = Math.fround(verts.y[ib]);
    const bz = Math.fround(verts.z[ib]);
    const cx = Math.fround(verts.x[ic]);
    const cy = Math.fround(verts.y[ic]);
    const cz = Math.fround(verts.z[ic]);
    const e1x = bx - ax;
    const e1y = by - ay;
    const e1z = bz - az;
    const e2x = cx - ax;
    const e2y = cy - ay;
    const e2z = cz - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    const facing = nx * (ax + bx + cx) + ny * (ay + by + cy) + nz * (az + bz + cz);
    // 只翻转明确朝内的（NaN 不小于 0，不会被误翻）。
    if (!(facing < 0)) continue;
    if (fixed === null) {
      fixed = indices.slice();
    }
    fixed[t + 1] = ic;
    fixed[t + 2] = ib;
  }
  return fixed ?? indices;
}

// ── PolygonGeometry ──────────────────────────────────────────────────────────

/**
 * PolygonGeometry - Triangulates a spherical polygon and returns interleaved
 * buffers, in normalized ECEF space (Earth equatorial radius = 1.0).
 *
 * The polygon is projected onto the local east-north plane built at the first
 * vertex (inverse of `Transforms.eastNorthUpToFixedFrame`), triangulated in
 * 2D with a self-implemented earcut, then the vertices are restored on the
 * sphere (radius `1 + height`, `height` in normalized units; or on their own
 * radii with `perPositionHeight`). Output normals
 * face outward from the globe; triangles wind CCW when seen from outside.
 *
 * 三角化之后按 {@link PolygonGeometryOptions.maxEdgeLength} 做最长边中点细分：
 * earcut 只在环顶点之间连边，长边的弦会沉到球面下，细分把新顶点放回球面弧上。
 * 贴地模式（`heightReference: 'clampToGround'`）在此之后再按地形起伏做质心偏差
 * 驱动的细分（{@link _refineByClampDeviation}）：平面片离地形超过 1 米（低于地表图元
 * 深度偏置的 1.5 米）的三角形一分为四，按层推进，直到跟住地形或三角形小于 60 米。
 *
 * 最后过一道球面朝向校正（{@link fixSphericalWinding}）：earcut 的针状三角形
 * 放回球面后可能朝内，这里把它翻回朝外。所以「从球外看逆时针」对任何形状都
 * 成立；代价是原本朝内的三角形绕序会变——关闭细分时的输出与校正引入前
 * 「除朝内三角形被翻转外逐位相同」，没有朝内三角形的形状逐位相同。
 */
export class PolygonGeometry {
  /**
   * Build the polygon geometry.
   *
   * @param positions - outer ring in normalized ECEF (Earth radius = 1),
   *                    either winding; output is winding-normalized.
   * @param options   - height / holes / maxEdgeLength / heightReference / perPositionHeight 等
   */
  static fromCartesianPositions(
    positions: Cartesian3[],
    options: PolygonGeometryOptions = {}
  ): InterleavedGeometryBuffers {
    if (positions.length < 3) {
      return GeometryPipeline.emptyBuffers();
    }

    const height = options.height ?? 0.0;
    const holes = options.holes ?? [];
    const keepRadius = options.perPositionHeight === true;

    // Terrain clamping pass: snap every ring vertex onto the terrain surface
    // before triangulation. No-op unless heightReference === 'clampToGround'
    // and a sampler was provided; the input arrays are never modified.
    const sample = options.sampleHeight;
    const terrainClamped =
      options.heightReference === 'clampToGround' && typeof sample === 'function';
    // 建几何期间的采样器：记忆化 + 采样次数预算，环顶点贴地 / 最长边细分的中点 /
    // 质心偏差细分共用一份（见 createClampSampleBudget）。
    const budget = terrainClamped && sample
      ? createClampSampleBudget(sample, CLAMP_MAX_POLYGON_SAMPLES)
      : null;
    const clampSample = budget !== null ? budget.sample : undefined;
    const rings: Cartesian3[][] = [positions, ...holes].map((ring) =>
      terrainClamped && clampSample
        ? ring.map((p) => Measure.clampToTerrain(p, clampSample))
        : ring,
    );

    // Local ENU frame at the first (possibly terrain-clamped) vertex; project
    // onto its east-north plane.
    const origin = rings[0][0];
    const enu = Transforms.eastNorthUpToFixedFrame(origin);
    const inverse = Matrix4.inverse(enu, new Matrix4());
    const inv = inverse.values;
    const flat: number[] = [];             // [east, north] pairs
    const sourcePoints: Cartesian3[] = []; // same order as `flat`
    const holeIndices: number[] = [];

    let eastMin = Infinity, eastMax = -Infinity;
    let northMin = Infinity, northMax = -Infinity;

    for (let r = 0; r < rings.length; r++) {
      if (r > 0) holeIndices.push(flat.length / 2);
      const ring = rings[r];
      if (ring.length < 3) {
        return GeometryPipeline.emptyBuffers();
      }
      for (const p of ring) {
        const east = inv[0] * p.x + inv[4] * p.y + inv[8] * p.z + inv[12];
        const north = inv[1] * p.x + inv[5] * p.y + inv[9] * p.z + inv[13];
        flat.push(east, north);
        sourcePoints.push(p);
        eastMin = Math.min(eastMin, east);
        eastMax = Math.max(eastMax, east);
        northMin = Math.min(northMin, north);
        northMax = Math.max(northMax, north);
      }
    }

    const triangles = earcut2D(flat, holeIndices.length > 0 ? holeIndices : undefined, 2);
    if (triangles.length === 0) {
      return GeometryPipeline.emptyBuffers();
    }

    const vertexCount = sourcePoints.length;
    const eastRange = eastMax - eastMin > 1e-15 ? eastMax - eastMin : 1.0;
    const northRange = northMax - northMin > 1e-15 ? northMax - northMin : 1.0;

    // 顶点属性先以 f64 暂存（见 SurfaceVertexAttributes），环顶点在前。
    const verts: SurfaceVertexAttributes = {
      x: [], y: [], z: [], nx: [], ny: [], nz: [], u: [], v: [],
    };

    for (let i = 0; i < vertexCount; i++) {
      const src = sourcePoints[i];
      const len = Cartesian3.magnitude(src);
      const dir = len > 1e-15
        ? new Cartesian3(src.x / len, src.y / len, src.z / len)
        : new Cartesian3(0, 0, 1); // Degenerate position guard.

      // Terrain-clamped vertices carry their own radius (magnitude of the
      // clamped point, polar squash included); dir * len reproduces src.
      // perPositionHeight: 同样保留顶点自身的半径（顶点落在真椭球面上时不再被抬到
      // 1 + height 的球面）；其余情况放回 1 + height 平壳（旧契约）。
      const radius = terrainClamped || keepRadius ? len : 1.0 + height;

      verts.x.push(dir.x * radius);
      verts.y.push(dir.y * radius);
      verts.z.push(dir.z * radius);
      verts.nx.push(dir.x);
      verts.ny.push(dir.y);
      verts.nz.push(dir.z);
      verts.u.push((flat[i * 2] - eastMin) / eastRange);
      verts.v.push((flat[i * 2 + 1] - northMin) / northRange);
    }

    // 最长边中点细分：长边的弦沉在球面下，细分出的中点放回球面弧上。缺省上限
    // 随模式而定：贴地模式按面的大小取 5–50 公里（内部三角要跟住地形起伏，又不
    // 能让大面切出几十万个三角形），否则固定 50 公里；显式值（含 0 关闭）两个
    // 模式都照用。
    const maxEdgeLength = resolveMaxEdgeLength(
      options.maxEdgeLength,
      terrainClamped ? clampedMaxEdgeLength(positions, holes) : DEFAULT_MAX_EDGE_LENGTH,
    );
    let indices = maxEdgeLength > 0
      ? PolygonGeometry._subdivideByMaxEdge(triangles, verts, maxEdgeLength, (a, b) => {
          const mid = arcMidpoint(
            verts.x[a], verts.y[a], verts.z[a],
            verts.x[b], verts.y[b], verts.z[b],
          );
          // 贴地模式：中点同样贴地形（与「每个顶点贴地形」一致，走记忆化采样器）；
          // 否则两端半径相同，中点已落在同一个 `1 + height` 壳上。
          return clampSample ? Measure.clampToTerrain(mid, clampSample) : mid;
        })
      : triangles;

    // 贴地模式：最长边细分之后再按地形起伏做探针偏差驱动的细分（红—绿，无 T 形
    // 接缝），采样次数以 CLAMP_MAX_POLYGON_SAMPLES 为上限、墙钟时间以
    // clampTimeBudgetMs 为上限、单遍不重采；平地采样器下一个三角形都不加，输出与只做
    // 最长边细分时逐位相同。
    if (terrainClamped && budget) {
      indices = PolygonGeometry._refineByClampDeviation(
        indices,
        verts,
        budget,
        options.clampDeviationMetres ?? CLAMP_TRIANGLE_DEVIATION_METRES,
        options.clampMinTriangleMetres ?? CLAMP_MIN_TRIANGLE_METRES,
        CLAMP_MAX_TRIANGLES,
        options.clampTimeBudgetMs ?? CLAMP_TIME_BUDGET_MS,
      );
    }

    // 球面朝向校正：细分与关闭两条路都过（见 fixSphericalWinding）。没有朝内
    // 三角形时原样返回 indices，输出逐位不变。
    const outward = fixSphericalWinding(verts, indices);

    const totalVertexCount = verts.x.length;
    const positionsOut = new Float32Array(totalVertexCount * 3);
    const normalsOut = new Float32Array(totalVertexCount * 3);
    const uvsOut = new Float32Array(totalVertexCount * 2);
    for (let i = 0; i < totalVertexCount; i++) {
      const p = i * 3;
      const t = i * 2;
      positionsOut[p] = verts.x[i];
      positionsOut[p + 1] = verts.y[i];
      positionsOut[p + 2] = verts.z[i];
      normalsOut[p] = verts.nx[i];
      normalsOut[p + 1] = verts.ny[i];
      normalsOut[p + 2] = verts.nz[i];
      uvsOut[t] = verts.u[i];
      uvsOut[t + 1] = verts.v[i];
    }

    return {
      vertices: GeometryPipeline.interleave(positionsOut, normalsOut, uvsOut),
      indices: outward,
      vertexCount: totalVertexCount,
      indexCount: outward.length,
    };
  }

  /**
   * 最长边中点细分（{@link PolygonGeometryOptions.maxEdgeLength}）：红细分触发条件为
   * 「任一边（三维距离 × 地球半径）超过上限」，红—绿细分的机制见
   * {@link _subdivideWith}。触顶（叶三角形超过 `maxTriangleCount`）时 console.warn 一次。
   *
   * @param triangles        - earcut 输出的三角形表（索引指向 `verts` 的环顶点）
   * @param verts            - 顶点属性暂存；细分中点追加在其后
   * @param maxEdgeLength    - 最长边上限（米，> 0）
   * @param midpointOf       - 生成边 (a, b) 的球面弧中点位置（贴地模式返回贴地点）
   * @param maxTriangleCount - 细分产生的叶三角形总数上限（安全阀，见常量说明）
   * @returns 细分后的三角形表；没有边超限时原样返回 `triangles`
   */
  private static _subdivideByMaxEdge(
    triangles: Uint32Array,
    verts: SurfaceVertexAttributes,
    maxEdgeLength: number,
    midpointOf: (a: number, b: number) => Cartesian3,
    maxTriangleCount: number = MAX_DENSIFIED_TRIANGLE_COUNT,
  ): Uint32Array {
    const maxEdgeSq = (maxEdgeLength / Measure.EARTH_SCALE) ** 2;
    const edgeTooLong = (p: number, q: number): boolean => {
      const dx = verts.x[q] - verts.x[p];
      const dy = verts.y[q] - verts.y[p];
      const dz = verts.z[q] - verts.z[p];
      const lengthSq = dx * dx + dy * dy + dz * dz;
      // 非有限边长（输入含 NaN / ∞）细分也救不回来，按不超限处理。
      return Number.isFinite(lengthSq) && lengthSq > maxEdgeSq;
    };
    const result = PolygonGeometry._subdivideWith(
      triangles,
      verts,
      (a, b, c) => edgeTooLong(a, b) || edgeTooLong(b, c) || edgeTooLong(c, a),
      midpointOf,
      maxTriangleCount,
    );
    if (result.budgetExceeded) {
      console.warn(
        `[PolygonGeometry] 最长边细分触顶（超过 ${maxTriangleCount} 个三角形），` +
        '剩余三角形不再细分；请检查坐标是否为归一化 ECEF，或调大 maxEdgeLength。',
      );
    }
    return result.indices;
  }

  /**
   * 红—绿细分的核心（最长边细分与贴地质心偏差细分共用，触发条件由调用方给出）。
   * 分两步，结果是没有 T 形接缝的连续网格：
   *
   * 1. **红细分**：`isRed(a, b, c)` 为真的三角形在三条边的中点处一分为四，递归到
   *    不再为红（或触及深度 / 总量上限）。中点按「顶点索引对」缓存：公共边无论被
   *    哪个三角形先访问，拿到的都是同一个中点顶点。
   * 2. **绿细分**（补齐）：红细分会把 ≤ 上限的边也切出中点；而公共边对面的邻居
   *    可能自己并没有细分——只靠中点缓存挡不住这种 T 形接缝。红细分结束后，凡是
   *    有边被切开的叶三角形补切：1 条边被切开 → 中点连对面顶点，一分为二；2 条边
   *    → 两个中点相连，一分为三；3 条边 → 即红细分的一分为四。切出来的子三角形
   *    **再查一遍**，直到没有被切开的边（**迭代到不动点**）：一条边在邻居那一侧
   *    可能被切了不止一刀（邻居把半边再切一次时是「两个四分点 + 一个中点」），子
   *    三角形的边是原子边的两半，两半在缓存里若有更深一层的中点，要靠下一轮
   *    才查得到。
   *
   *    补切只用到叶三角形自己的边界点，新产生的边都在它内部、不会再碰到邻居；
   *    补切不产生新顶点，没被切开的叶子以后也不会再被切；邻居的红细分深度
   *    有限——所以迭代必然终止。
   *
   * 每个输出三角形都保持输入三角形的绕序（从球外看逆时针）。
   *
   * 深度 / 预算两项检查排在 `isRed` **之前**：预算用完之后剩下的三角形一律直接
   * 落为叶子，不再做细分判定——贴地质心偏差判定要采样一次地形，白做会成倍
   * 浪费采样器调用。
   *
   * @param triangles        - 输入三角形表（索引指向 `verts` 的顶点）
   * @param verts            - 顶点属性暂存；细分中点追加在其后
   * @param isRed            - 红细分触发条件（a、b、c 为顶点下标）
   * @param midpointOf       - 生成边 (a, b) 的中点位置（贴地模式返回贴地点）
   * @param maxTriangleCount - 细分产生的叶三角形总数上限
   * @param maxDepth         - 单次调用里红细分的递归深度上限（相对输入三角形计）。缺省
   *                          {@link MAX_EDGE_SUBDIVISION_DEPTH}（最长边细分：一路切到不超限）；
   *                          贴地偏差细分传 1 = 每个红叶子只切一刀（按层推进，见
   *                          `_refineByClampDeviation`）。触到深度上限的叶子直接落下、不做红判定。
   * @returns 细分后的三角形表（没有一个中点时原样返回 `triangles`）、是否触顶，以及
   *          绿补切追加的三角形数（> 0 表示有叶子是绿切出来的、未经 `isRed` 判定）
   */
  private static _subdivideWith(
    triangles: Uint32Array,
    verts: SurfaceVertexAttributes,
    isRed: (a: number, b: number, c: number) => boolean,
    midpointOf: (a: number, b: number) => Cartesian3,
    maxTriangleCount: number,
    maxDepth: number = MAX_EDGE_SUBDIVISION_DEPTH,
  ): { indices: Uint32Array; budgetExceeded: boolean; greenCuts: number } {
    // 「顶点索引对 → 中点索引」缓存，同时登记「这条边已被切开」。
    const midpoints = new Map<number, number>();
    // 红细分后的叶三角形（a、b、c 连续存放）。
    const leaves: number[] = [];
    let budgetExceeded = false;

    const edgeKey = (p: number, q: number): number =>
      Math.min(p, q) * MIDPOINT_KEY_STRIDE + Math.max(p, q);

    const midpointIndex = (p: number, q: number): number => {
      const key = edgeKey(p, q);
      const cached = midpoints.get(key);
      if (cached !== undefined) {
        return cached;
      }
      const position = midpointOf(p, q);
      const len = Math.sqrt(
        position.x * position.x + position.y * position.y + position.z * position.z,
      );
      // 零向量守卫与环顶点一致：法线取 (0, 0, 1)。
      const inv = len > 1e-15 ? 1 / len : 0;
      const index = verts.x.length;
      verts.x.push(position.x);
      verts.y.push(position.y);
      verts.z.push(position.z);
      verts.nx.push(position.x * inv);
      verts.ny.push(position.y * inv);
      verts.nz.push(inv > 0 ? position.z * inv : 1);
      verts.u.push((verts.u[p] + verts.u[q]) / 2);
      verts.v.push((verts.v[p] + verts.v[q]) / 2);
      midpoints.set(key, index);
      return index;
    };

    const refine = (a: number, b: number, c: number, depth: number): void => {
      if (depth >= maxDepth) {
        leaves.push(a, b, c);
        return;
      }
      if (leaves.length >= maxTriangleCount * 3) {
        // 预算用完：排在 isRed 之前，剩余三角形不再做细分判定（见方法注释）。
        budgetExceeded = true;
        leaves.push(a, b, c);
        return;
      }
      if (!isRed(a, b, c)) {
        leaves.push(a, b, c);
        return;
      }
      const ab = midpointIndex(a, b);
      const bc = midpointIndex(b, c);
      const ca = midpointIndex(c, a);
      // 四个子三角形都沿用 a → b → c 的绕序。
      refine(a, ab, ca, depth + 1);
      refine(ab, b, bc, depth + 1);
      refine(ca, bc, c, depth + 1);
      refine(ab, bc, ca, depth + 1);
    };

    for (let t = 0; t < triangles.length; t += 3) {
      refine(triangles[t], triangles[t + 1], triangles[t + 2], 0);
    }

    if (midpoints.size === 0) {
      return { indices: triangles, budgetExceeded, greenCuts: 0 }; // 没有三角形变红：原样返回。
    }

    // ── 绿细分：给「有边被邻居切开」的叶三角形补切，迭代到不再有切开为止 ──
    const mid = (p: number, q: number): number => midpoints.get(edgeKey(p, q)) ?? -1;
    const out: number[] = [];

    /**
     * 补切一个叶三角形，并对切出来的子三角形**再查一遍**，直到没有被切开的边。
     *
     * 一条边在邻居那一侧可能被切了不止一刀：邻居把半边再切一次时，这条边上是
     * 「两个四分点 + 一个中点」，只补一个中点的话四分点处仍留着 T 形接缝。子
     * 三角形的边是原子边的两半，两半在缓存里若有更深一层的中点，下一层递归会
     * 查到并继续切。补切不产生新顶点，所以没被切开的叶子以后也不会再被切；
     * 邻居的红细分深度有限，递归必然终止。
     *
     * 这等价于「一遍遍对所有叶三角形补切，直到某一遍没有任何切开」，但只复查
     * 被切开的叶子的子三角形。
     */
    const green = (a: number, b: number, c: number): void => {
      const tri = [a, b, c];
      // cut[i] = 边 (tri[i] → tri[(i + 1) % 3]) 上的中点（没被切开则为 -1）：
      // cut[0] = b→c、cut[1] = c→a、cut[2] = a→b。
      const cut = [mid(b, c), mid(c, a), mid(a, b)];
      const cutCount = (cut[0] >= 0 ? 1 : 0) + (cut[1] >= 0 ? 1 : 0) + (cut[2] >= 0 ? 1 : 0);
      if (cutCount === 0) {
        out.push(a, b, c);
        return;
      }

      // 轮换成 (A, B, C)，让被切开的边落在规范位置上（边 (tri[i] → tri[i+1])
      // 对应 cut[(i + 2) % 3]）：
      //   1 条边被切开 → 被切开的是 A–B；
      //   2 条边被切开 → 没被切开的是 B–C（A 是两条被切边的公共顶点）；
      //   3 条边被切开 → 不轮换。
      let r = 0;
      if (cutCount === 1) {
        r = cut[0] >= 0 ? 1 : cut[1] >= 0 ? 2 : 0;
      } else if (cutCount === 2) {
        r = cut[0] < 0 ? 0 : cut[1] < 0 ? 1 : 2;
      }
      const A = tri[r];
      const B = tri[(r + 1) % 3];
      const C = tri[(r + 2) % 3];
      const M = cut[(r + 2) % 3]; // A–B 的中点
      const N = cut[(r + 1) % 3]; // C–A 的中点（只有 A–B 被切开时为 -1，用不到）
      if (cutCount === 1) {
        // 中点连对面顶点，一分为二。
        green(A, M, C);
        green(M, B, C);
      } else if (cutCount === 2) {
        // 两个中点相连，一分为三。
        green(A, M, N);
        green(M, B, N);
        green(B, C, N);
      } else {
        // 三条边都被切开：即红细分的一分为四。
        const K = cut[r]; // B–C 的中点
        green(A, M, N);
        green(M, B, K);
        green(N, K, C);
        green(M, K, N);
      }
    };

    for (let t = 0; t < leaves.length; t += 3) {
      green(leaves[t], leaves[t + 1], leaves[t + 2]);
    }

    // 绿补切追加的三角形数：> 0 说明有叶子是绿切出来的（不是红三角形的后代）。
    const greenCuts = out.length / 3 - leaves.length / 3;
    return { indices: Uint32Array.from(out), budgetExceeded, greenCuts };
  }

  /**
   * 贴地多边形的质心偏差驱动细分（2026-11-28，`heightReference: 'clampToGround'`）。
   * 接在最长边细分之后，对当前每个叶三角形（各顶点已贴地，高程 ha / hb / hc 由
   * 贴地点反推）检查：
   *
   *     |h(质心) − (ha + hb + hc) / 3| > deviationMetres        或
   *     |h(边中点) − (两端高程平均)| > deviationMetres           （三条边任一）
   *
   * 第三轮起 4 个探针：质心 = 三顶点方向之和的方向（球面质心），h 在那里贴地采样一次，
   * (ha + hb + hc) / 3 是平面片在质心处的高度；三条边的中点各采一次（与切点同一函数
   * `midpointOf`，相邻三角形共享的边第二次走记忆化缓存），与两端高程平均比较。只测质心
   * 保证不了整块平面片的最大偏差。任一探针超过阈值且三角形地面尺寸（最长边的地面长度：
   * 两端径向夹角 × 平均模长 × 地球半径，与折线 `_refineClampedMidpoints` 的段长同一定义）
   * > minTriangleMetres → 红色一分为四，邻居按既有红—绿机制补切。不用三维弦长当尺寸：
   * 贴地点的高差会把它撑大，尺寸下限应按地面范围算。
   *
   * 大白话：固定间距的最长边细分只管三角形多大，不管地形起伏；一块平面片跨过
   * 山脊时整个面都在地形之下或之上。这里只在平面片离地形太远的地方继续切。
   *
   * **后置条件：采样预算 / 墙钟时间未触顶时，收敛后每个地面尺寸 > 下限的叶三角形，4 个探针处的
   * 偏差都 ≤ 阈值。** 红三角形的子三角形与绿补切切出来的子三角形在下一轮都要判定
   * ——所以每轮之后只要还有叶子变红，就从当前索引表出发（新的中点缓存）再跑一轮，
   * 直到没有叶三角形变红（见轮询）。
   *
   * **按层推进（2026-12-06 起；原为深度优先切到底）**：每轮里每个红叶子只切一刀
   * （`_subdivideWith` 的深度上限 = 1），整个面逐层一起变细。原实现让一个红三角形一路切到
   * 收敛才轮到下一个：大面上预算 / 时间先到，索引表靠后的三角形一片都没细化——14 页
   * 57×44 公里的贴地面（预算 60000 次采样）实测约四分之一面积切到 60 米、其余仍是 5 公里的
   * 平面片，整片整片沉在丘陵地形之下（像素覆盖率 76%）；按层推进后同样的预算花在整个面上，
   * 各处粗细一致。判过「不红」的叶子顶点不再变、以后也不红，记进 `greenKeys` 不再探针；
   * 绿补切切出的子三角形不在其中，照常判定。
   *
   * 阈值与 {@link CLAMP_TRIANGLE_DEVIATION_METRES} / 下限与 {@link CLAMP_MIN_TRIANGLE_METRES}
   * 的取值依据见 `src/math/GeodeticHeight.ts`：平面片比地形低的部分只有不超过地表图元的
   * 深度偏置才赢得过深度测试，阈值必须低于偏置；下限要低于地形网格的格距，平面片才大多
   * 落在同一个地形三角形内（共面 → 偏置一定赢）。
   *
   * 预算（第三轮起按采样次数计、单遍不重采）：采样走 `budget`（记忆化 + 调用计数，
   * 见 {@link createClampSampleBudget}）；红判定要求剩余预算 ≥ 4 个探针 + 最多 3 个
   * 切点（{@link CLAMP_SAMPLES_PER_RED_CHECK}），不够即返回 false（不再采样），本轮结束
   * 即停——剩余叶三角形保持原样，**不告警**（大多边形触顶是预期行为，且地形流送期间
   * 每 500 ms 重建一次，打日志会刷屏）。墙钟时间上限（第四轮起）与采样预算并行、谁先到
   * 谁停：进入细分时开始计时，每做一次探针前检查已用时间（每
   * {@link CLAMP_TIME_CHECK_INTERVAL} 次读一次时钟），达到上限同样按不细分处理。
   * 叶三角形总数另以 `maxTriangleCount` 为硬上限（每轮开始前与红细分中都查）。不再
   * 「阈值翻倍 → 从头来」：那种整轮重采让 14 页 0.6°×0.4° 的面首建 12 秒、换机位后
   * 重建 480 秒。最长边细分已把采样预算用完 / 三角形数已占满时不做。
   *
   * 平地采样器下各探针偏差恒为 0：一个三角形都不变红，原样返回输入（逐位相同）。
   *
   * @param triangles        - 最长边细分后的三角形表（索引指向 `verts`）
   * @param verts            - 顶点属性暂存；细分中点追加在其后
   * @param budget           - 建几何期间的记忆化采样器与采样次数预算
   * @param deviationMetres  - 探针偏差阈值（米）
   * @param minTriangleMetres- 不再细分的三角形地面尺寸下限（米，最长边的地面长度）
   * @param maxTriangleCount - 三角形数硬上限（叶三角形数）
   * @param timeBudgetMs     - 细分的墙钟时间上限（毫秒）；`Infinity` / `NaN` 关闭，`0` = 不细分
   * @returns 细分后的三角形表；没有三角形变红时原样返回 `triangles`
   */
  private static _refineByClampDeviation(
    triangles: Uint32Array,
    verts: SurfaceVertexAttributes,
    budget: ClampSampleBudget,
    deviationMetres: number,
    minTriangleMetres: number,
    maxTriangleCount: number,
    timeBudgetMs: number,
  ): Uint32Array {
    const budgetEntries = maxTriangleCount * 3;
    if (triangles.length >= budgetEntries || budget.exhausted()) {
      return triangles;
    }
    const sample = budget.sample;
    // 尺寸下限（米）；非正 / 非有限 = 不设下限（任何非退化三角形都参与判定）。
    const minSizeMetres =
      Number.isFinite(minTriangleMetres) && minTriangleMetres > 0 ? minTriangleMetres : 0;
    // 墙钟时间上限：进入细分时开始计时，每 CLAMP_TIME_CHECK_INTERVAL 次探针读一次时钟；
    // 已用时间达到上限后红判定一律按「不细分」处理（与采样预算并行，谁先到谁停）。
    const startMs = performance.now();
    let sinceClock = 0;
    let elapsedMs = 0;
    const timeExceeded = (): boolean => {
      if (++sinceClock >= CLAMP_TIME_CHECK_INTERVAL) {
        sinceClock = 0;
        elapsedMs = performance.now() - startMs;
      }
      return elapsedMs >= timeBudgetMs;
    };
    const midpointOf = (a: number, b: number): Cartesian3 =>
      Measure.clampToTerrain(
        arcMidpoint(
          verts.x[a], verts.y[a], verts.z[a],
          verts.x[b], verts.y[b], verts.z[b],
        ),
        sample,
      );

    // 顶点高程按需从贴地点反推（一个顶点被多个三角形共用，算一次就缓存）。
    const heights: number[] = [];
    const heightOf = (i: number): number => {
      const cached = heights[i];
      if (cached !== undefined) {
        return cached;
      }
      const height = radialHeightMetres(verts.x[i], verts.y[i], verts.z[i]);
      heights[i] = height;
      return height;
    };
    /** 边 (p, q) 的地面长度（米）：两端径向夹角 × 平均模长 × 地球半径。 */
    const groundEdgeMetres = (p: number, q: number): number => {
      const px = verts.x[p];
      const py = verts.y[p];
      const pz = verts.z[p];
      const qx = verts.x[q];
      const qy = verts.y[q];
      const qz = verts.z[q];
      const rp = Math.sqrt(px * px + py * py + pz * pz);
      const rq = Math.sqrt(qx * qx + qy * qy + qz * qz);
      const dot = (px * qx + py * qy + pz * qz) / (rp * rq);
      const angle = Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
      return angle * ((rp + rq) / 2) * Measure.EARTH_SCALE;
    };
    /** 边 (p, q) 的中点探针：与切点同一函数（`midpointOf`）采样，切分时缓存命中、不重复采。 */
    const edgeMidpointExceeds = (p: number, q: number, hp: number, hq: number): boolean => {
      if (timeExceeded()) {
        return false; // 时间用完：按不细分处理
      }
      const mid = midpointOf(p, q);
      const midHeight = radialHeightMetres(mid.x, mid.y, mid.z);
      return Math.abs(midHeight - (hp + hq) / 2) > deviationMetres;
    };
    // 判过「不红」的叶三角形（顶点不再变 → 以后也不红）：键 = a·2³⁴ + b·2¹⁷ + c（三个下标都
    // < 2¹⁷ 时是精确的 f64 整数；下标更大就不缓存，只是多探几针）。按层推进后每轮都要
    // 过一遍全部叶子，没有这份记录就是每轮把整个面重探一遍（都走记忆化缓存，但 CPU 照花）。
    const greenKeys = new Set<number>();
    const triKey = (a: number, b: number, c: number): number =>
      a < TRIANGLE_KEY_LIMIT && b < TRIANGLE_KEY_LIMIT && c < TRIANGLE_KEY_LIMIT
        ? (a * TRIANGLE_KEY_LIMIT + b) * TRIANGLE_KEY_LIMIT + c
        : -1;
    const isRed = (a: number, b: number, c: number): boolean => {
      // 墙钟时间用完：按不细分处理（剩余叶三角形保持原样）。
      if (timeExceeded()) {
        return false;
      }
      const key = triKey(a, b, c);
      if (key >= 0 && greenKeys.has(key)) {
        return false;
      }
      // 地面尺寸 = 最长边的地面长度。非有限（退化顶点）比较为假 = 不细分。
      const groundSize = Math.max(
        groundEdgeMetres(a, b), groundEdgeMetres(b, c), groundEdgeMetres(c, a),
      );
      if (!(groundSize > minSizeMetres)) {
        if (key >= 0) greenKeys.add(key);
        return false;
      }
      // 采样预算：剩余不够「4 个探针 + 最多 3 个切点」就不再采样，按不细分处理
      // （剩余叶三角形保持原样）。
      if (budget.remaining() < CLAMP_SAMPLES_PER_RED_CHECK) {
        return false;
      }
      const ha = heightOf(a);
      const hb = heightOf(b);
      const hc = heightOf(c);
      // 探针 1：质心（球面质心方向贴地采样）vs 平面片在质心处的高度 (ha + hb + hc) / 3。
      const centroid = Measure.clampToTerrain(new Cartesian3(
        verts.x[a] + verts.x[b] + verts.x[c],
        verts.y[a] + verts.y[b] + verts.y[c],
        verts.z[a] + verts.z[b] + verts.z[c],
      ), sample);
      const centroidHeight = radialHeightMetres(centroid.x, centroid.y, centroid.z);
      if (Math.abs(centroidHeight - (ha + hb + hc) / 3) > deviationMetres) {
        return true;
      }
      // 探针 2–4：三条边的中点 vs 两端高程平均；相邻三角形共享同一条边，第二次走缓存。
      const exceeds =
        edgeMidpointExceeds(a, b, ha, hb) ||
        edgeMidpointExceeds(b, c, hb, hc) ||
        edgeMidpointExceeds(c, a, hc, ha);
      if (!exceeds && key >= 0) {
        greenKeys.add(key);
      }
      return exceeds;
    };

    // ── 轮询（按层推进）：每轮对当前全部叶三角形做红判定，红叶子只切一刀 ──
    // 停止条件：本轮没有叶三角形变红（收敛）；或采样预算 / 墙钟时间 / 三角形数触顶
    // （剩余叶子保持）。轮数上限是安全阀：每轮变红的叶子尺寸减半，尺寸下限保证有限轮内
    // 必收敛（5 公里切到 60 米 6 轮，50 公里 10 轮，再加绿补切子三角形的补判轮数）。
    let current = triangles;
    for (let round = 0; round < CLAMP_TRIANGLE_MAX_ROUNDS; round++) {
      if (current.length >= budgetEntries || budget.exhausted() || timeExceeded()) {
        break;
      }
      const input = current;
      const result = PolygonGeometry._subdivideWith(
        current, verts, isRed, midpointOf, maxTriangleCount, 1,
      );
      current = result.indices;
      if (result.budgetExceeded) {
        break; // 三角形数触顶：剩余叶子不再细分。
      }
      if (current === input) {
        break; // 本轮没有任何叶子变红：收敛。
      }
    }
    return current;
  }
}

export default PolygonGeometry;
