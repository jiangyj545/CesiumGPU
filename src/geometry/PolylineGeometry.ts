import { Cartesian3 } from '../math/Cartesian3';
import { Cartographic } from '../math/Cartographic';
import {
  CLAMP_DEVIATION_METRES,
  CLAMP_MAX_DEPTH,
  CLAMP_MAX_SAMPLES,
  CLAMP_MIN_SEGMENT_METRES,
  CLAMP_TIME_BUDGET_MS,
  CLAMP_TIME_CHECK_INTERVAL,
  GROUND_CHORD_MAX_LENGTH_METRES,
  isNearGround,
  radialHeightMetres,
} from '../math/GeodeticHeight';
import { Measure } from '../analysis/Measure';
import { GeometryPipeline } from './GeometryPipeline';
import type { InterleavedGeometryBuffers } from './GeometryPipeline';

export interface PolylineGeometryOptions {
  /**
   * Full ribbon width, in normalized world units (Earth equatorial radius = 1).
   * Note: 1 unit ~ 6378 km, so the default 0.001 ~ 6.4 km on the surface.
   * Ignored when `screenSpaceWidth` is set. Default: 0.001
   */
  width?: number;
  /**
   * Screen-space constant width mode (CesiumJS polyline semantics): the
   * ribbon is NOT baked into the positions. Vertices carry the bare
   * centreline in `position`, the unit side vector in `normal`, and the
   * edge sign in `uv.y` ∈ {0,1}; the render pipeline expands them to a
   * constant pixel width in its vertex shader (see `TransparentShader`).
   * Only valid for pipelines that perform the screen-space expansion —
   * ordinary world-space pipelines would render a zero-width line.
   */
  screenSpaceWidth?: boolean;
  /**
   * Vertex height mode.
   * - `'none'` (default): positions are used as-is.
   * - `'clampToGround'`: every vertex is snapped onto the terrain surface
   *   before the ribbon is built, and each segment is densified along the
   *   great circle (spherical step 2 degrees, at least 32 subdivisions) so
   *   the line follows valleys between vertices instead of cutting through
   *   them. 贴地模式沿用这套既有加密规则，{@link maxEdgeLength} 不生效；2026-11-27
   *   起每份子段的地面弧长也不超过 5 公里（`GROUND_CHORD_MAX_LENGTH_METRES`，见
   *   `_clampForTerrain`）。2026-11-28 起，均匀细分之后再按地形起伏做**探针偏差
   *   驱动的递归细分**（四分点 / 中点 / 四分之三点三处探针，见 `_refineClampedMidpoints`）：
   *   两个贴地点之间隔着一道山脊时，直线不再从山体内部穿过去；平地（采样器返回常量）
   *   下一个点都不加。
   *
   * Requires {@link sampleHeight}; without it this behaves as `'none'`.
   */
  heightReference?: 'none' | 'clampToGround';
  /**
   * Terrain height sampler `(lonDeg, latDeg) => heightMetres`, typically
   * bound to `globe.terrainLayer.sampleHeight` by the caller. The geometry
   * module never imports the terrain stack — the callback keeps layering
   * clean. Required by `heightReference: 'clampToGround'`.
   */
  sampleHeight?: (lon: number, lat: number) => number;
  /**
   * 贴地模式下自适应细分的**探针偏差阈值**（米），缺省 `CLAMP_DEVIATION_METRES`
   * （0.5，`src/math/GeodeticHeight.ts`）。均匀细分之后，对每对相邻贴地点 a、b 在段上
   * t = 0.25 / 0.5 / 0.75 三处（四分点、中点、四分之三点）各取 slerp 点贴地采样：任一
   * 处的真实地形高程与两端高程线性插值 (1−t)·ha + t·hb 之差超过阈值，就在中点处一分为二
   * 并对两半递归（四分点随之成为子段的中点探针，不重复采样）。只测中点保证不了整段弦
   * 的最大偏差——四分点处可以比中点大。其余停止条件：段地面长度 ≤
   * {@link clampMinSegmentMetres}、递归深度 ≥ 10、整条折线的采样预算（16384 次采样器
   * 调用，含均匀细分）用完。
   *
   * 原样参与比较：`Infinity` / `NaN` = 永不超阈 = 关闭自适应细分（输出与只有均匀
   * 细分时逐点相同）；`0` / 负数 = 只要偏差非零就细分（仍受另外三个停止条件约束）。
   * 只在 `heightReference: 'clampToGround'` 且有采样器时生效。
   */
  clampDeviationMetres?: number;
  /**
   * 贴地模式下自适应中点细分的**最小段地面长度**（米），缺省
   * `CLAMP_MIN_SEGMENT_METRES`（25）：地面长度不超过它的段不再细分（地面长度 =
   * 两端径向夹角 × 平均模长 × 地球半径，与均匀细分同一定义）。`0` / 负数 = 不设
   * 下限（只受深度与预算约束）。只在 `'clampToGround'` 且有采样器时生效。
   */
  clampMinSegmentMetres?: number;
  /**
   * 贴地模式下自适应细分的**墙钟时间上限**（毫秒），缺省 `CLAMP_TIME_BUDGET_MS`（80，
   * `src/math/GeodeticHeight.ts`）。进入细分时开始计时，之后每做一次探针前检查已用时间
   * （每 64 次探针读一次时钟），达到上限就按「不细分」处理——剩余段保持，采样预算的
   * 计数逻辑不变，谁先到谁停。与机器速度 / 采样器单次成本解耦靠它：采样预算只管最坏
   * 采样次数。`Infinity` 关闭（测试用它保证确定性）；`0` = 不做自适应细分（输出与只有
   * 均匀细分时逐点相同）；`NaN` 视同关闭。只在 `'clampToGround'` 且有采样器时生效。
   */
  clampTimeBudgetMs?: number;
  /**
   * 每段的**地面弧长上限**（米），默认 50000（50 公里；两端都贴地的段缺省 5 公里，
   * 见下）。
   *
   * 默认模式（非贴地）下，一段按「两端径向夹角 × 平均半径」换算的地面弧长超过
   * 上限时，沿球面弧等分成 `ceil(弧长 / 上限)` 个子段。不加密时两个远点之间是
   * 一条直线弦，中点沉到地表下（弦高 = R·(1 − cos(θ/2))：3000 公里的段低
   * 约 176 公里），远机位下整条线被深度遮挡看不见。
   *
   * - 子段中间点 = 两端径向单位向量 slerp 的方向 × 线性插值半径；
   * - **只在两端同壳的段上插值**（`|ra − rb| ≤ 0.1 × max(ra, rb)`）：地面点到
   *   卫星这类跨壳的直线段保持原样，否则直线会被弯成弧；
   * - 贴地模式（`heightReference: 'clampToGround'` 且有采样器）见上，不生效；
   * - `uv.u` 仍按相邻点弦长累加，加密后即各子段弦长之和（≈ 真实弧长）。
   *
   * **缺省（不传）时分两档**：浮空的段 50 公里；**两端大地高都在 ±100 m 内**的
   * 近地段 5 公里（`GROUND_CHORD_MAX_LENGTH_METRES`，`src/math/GeodeticHeight.ts`）。
   * 依据：直线弦的中点比球面低 L² / (8R)——50 公里低 49 m、5 公里只低 0.49 m，
   * 后者才在地表图元深度偏置（δ_min = 1.5 m）盖得住的范围内；贴在地面的线若
   * 不切细，中段会沉到影像壳以下被盖住。**显式传了值（含 0 关闭）只按显式值，
   * 不叠加近地规则**（用户的显式选择优先）：贴地的线若显式给大值（如 50 公里），
   * 子段中点会沉到地表下 49 米、被影像盖住。
   *
   * `0`、负数、`Infinity`、`NaN` 表示关闭（输出与不加密时逐位相同）。
   */
  maxEdgeLength?: number;
}

/** Squared length below which a segment is treated as degenerate. */
const DEGENERATE_EPSILON_SQ = 1e-20;
/** Densification step for clamped polylines: at most 2 degrees of arc per sub-vertex. */
const DENSIFY_STEP_DEG = 2.0;
/** Minimum number of subdivisions per segment when clamping (bounds sag between vertices). */
const MIN_SUBDIVISIONS = 32;
/**
 * `maxEdgeLength` 的默认值（米）：每段地面弧长上限 50 公里。未传该选项时两端都
 * 贴地的段另取 `GROUND_CHORD_MAX_LENGTH_METRES`（5 公里），见 `_densifyByMaxEdge`。
 */
const DEFAULT_MAX_EDGE_LENGTH = 50_000;
/**
 * 「两端同壳」判据的相对容差：`|ra − rb| ≤ 0.1 × max(ra, rb)` 才沿球面弧加密。
 * 地面点（r ≈ 1）到卫星（r ≈ 6.6）的直线段若按「角度均匀 + 半径线性」插值，
 * 中点会偏离原直线几千公里。
 */
const SAME_SHELL_RELATIVE_TOLERANCE = 0.1;
/** 近似对跖阈值：两端径向单位向量点积 ≤ −1 + 1e-9 时 slerp 无定义。 */
const ANTIPODAL_EPSILON = 1e-9;
/**
 * 单段加密步数上限（安全阀）。正常数据到不了：赤道半圈约 400 步、静止轨道
 * （r ≈ 6.6）半圈约 2650 步；把米制坐标误当归一化坐标传入时弧长会大出几百万倍，
 * 没有上限一个段就能切出上亿个点。近地规则（5 公里）下赤道半圈约 4008 步仍在上限
 * 内；整圈（约 8015 步）会被截到 4096（每步约 9.8 公里）。
 */
const MAX_DENSIFY_STEPS_PER_SEGMENT = 4096;

/**
 * 解析 `maxEdgeLength`：缺省取默认值；有限正数原样使用（米）；
 * 0、负数、`Infinity`、`NaN` 一律视为关闭（返回 0）。
 */
function resolveMaxEdgeLength(value: number | undefined): number {
  if (value === undefined) {
    return DEFAULT_MAX_EDGE_LENGTH;
  }
  return Number.isFinite(value) && value > 0 ? value : 0;
}

/**
 * PolylineGeometry - Expands a polyline into a triangle ribbon, in
 * normalized ECEF space (Earth equatorial radius = 1.0).
 *
 * Two width modes:
 * - **world** (default): a camera-independent ribbon; left/right offsets
 *   are `width/2` along a side vector in the surface tangent plane, so the
 *   ribbon hugs the globe regardless of the view direction.
 * - **screenSpaceWidth**: vertices stay on the centreline (`position`),
 *   carry the unit side vector (`normal`) and the edge sign (`uv.y` ∈
 *   {0,1}); the vertex shader expands them to a constant pixel width
 *   (CesiumJS polyline semantics).
 *
 * Each segment emits 4 vertices and 2 triangles（默认模式先按
 * {@link PolylineGeometryOptions.maxEdgeLength} 沿球面弧加密，加密后指每个子段）。
 *
 * Per-vertex uv: `u` accumulates arc length along the line (normalized world
 * units, usable by dash/flow materials); `v` is 0 on the left edge, 1 on the
 * right edge.
 */
export class PolylineGeometry {
  /**
   * Build the ribbon geometry for a polyline.
   *
   * @param positions - polyline points in normalized ECEF (Earth radius = 1)
   * @param options   - ribbon options
   */
  static fromCartesianPositions(
    positions: Cartesian3[],
    options: PolylineGeometryOptions = {}
  ): InterleavedGeometryBuffers {
    // Terrain clamping (incl. along-line densification); no-op unless
    // heightReference === 'clampToGround' and a sampler was provided.
    positions = PolylineGeometry._clampForTerrain(positions, options);
    // 默认模式的沿球面弧加密（maxEdgeLength）；贴地模式沿用上一步的既有加密。
    positions = PolylineGeometry._densifyByMaxEdge(positions, options);

    const n = positions.length;
    if (n < 2) {
      return GeometryPipeline.emptyBuffers();
    }

    const width = options.width ?? 0.001;
    const halfWidth = width / 2;
    const screenSpace = options.screenSpaceWidth === true;

    // Per-point tangents (adjacent-segment average for interior points).
    const tangents = PolylineGeometry._computeTangents(positions);
    if (tangents.length !== n) {
      return GeometryPipeline.emptyBuffers();
    }

    // Per-point side vectors and cumulative arc length.
    const sides: Cartesian3[] = new Array(n);
    const cumulative = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      sides[i] = PolylineGeometry._computeSide(positions[i], tangents[i]);
      if (i > 0) {
        cumulative[i] = cumulative[i - 1] + Cartesian3.distance(positions[i - 1], positions[i]);
      }
    }

    const segmentCount = n - 1;
    const vertexCount = segmentCount * 4;
    const indexCount = segmentCount * 6;

    const positionsOut = new Float32Array(vertexCount * 3);
    const normalsOut = new Float32Array(vertexCount * 3);
    const uvsOut = new Float32Array(vertexCount * 2);
    const indices = new Uint32Array(indexCount);

    let pi = 0;
    let ti = 0;
    let ii = 0;

    for (let seg = 0; seg < segmentCount; seg++) {
      const i0 = seg;
      const i1 = seg + 1;
      const base = seg * 4;

      // Corner order: [L0, R0, L1, R1]; side = cross(tangent, radial).
      // screenSpaceWidth mode: positions stay on the centreline and the
      // normal slot carries the unit side vector — the render pipeline
      // expands the ribbon to a constant pixel width.
      const corners = screenSpace
        ? [positions[i0], positions[i0], positions[i1], positions[i1]]
        : [
            PolylineGeometry._offset(positions[i0], sides[i0], -halfWidth),
            PolylineGeometry._offset(positions[i0], sides[i0], halfWidth),
            PolylineGeometry._offset(positions[i1], sides[i1], -halfWidth),
            PolylineGeometry._offset(positions[i1], sides[i1], halfWidth),
          ];
      const attribNormals = screenSpace
        ? [sides[i0], sides[i0], sides[i1], sides[i1]]
        : [
            PolylineGeometry._radial(positions[i0]),
            PolylineGeometry._radial(positions[i0]),
            PolylineGeometry._radial(positions[i1]),
            PolylineGeometry._radial(positions[i1]),
          ];
      const vCoords = [0, 1, 0, 1];
      const uCoords = [cumulative[i0], cumulative[i0], cumulative[i1], cumulative[i1]];

      for (let c = 0; c < 4; c++) {
        const p = corners[c];
        const n = attribNormals[c];

        positionsOut[pi] = p.x;
        positionsOut[pi + 1] = p.y;
        positionsOut[pi + 2] = p.z;
        normalsOut[pi] = n.x;
        normalsOut[pi + 1] = n.y;
        normalsOut[pi + 2] = n.z;
        uvsOut[ti] = uCoords[c];
        uvsOut[ti + 1] = vCoords[c];
        pi += 3;
        ti += 2;
      }

      // Triangles (L0, R0, L1) and (R0, R1, L1): normals face outward.
      indices[ii++] = base;
      indices[ii++] = base + 1;
      indices[ii++] = base + 2;
      indices[ii++] = base + 1;
      indices[ii++] = base + 3;
      indices[ii++] = base + 2;
    }

    return {
      vertices: GeometryPipeline.interleave(positionsOut, normalsOut, uvsOut),
      indices,
      vertexCount,
      indexCount,
    };
  }

  /**
   * 把一条折线沿地表（球面弧）加密到每段不超过 `maxEdgeLengthMetres`（米）——
   * 默认模式 {@link PolylineGeometryOptions.maxEdgeLength} 的加密规则，公开给
   * 其他几何 / 特效复用（如 FlowArrow 的中心线）；{@link fromCartesianPositions}
   * 自己也走这里，规则只有这一份。
   *
   * - 每段的地面弧长 = 两端径向夹角 × 平均半径 × 地球半径，超过上限才等分成
   *   `ceil(弧长 / 上限)` 个子段（每段最多 4096 步），中间点 = 两端径向单位
   *   向量 slerp 的方向 × 线性插值半径（同壳判定、对跖退化见 `_arcPointAt`）；
   * - **只在两端同壳的段上插值**（`|ra − rb| ≤ 0.1 × max(ra, rb)`）：跨壳的直线段
   *   （地面 → 卫星）保持原样，否则直线会被弯成弧；
   * - **近地规则**（`maxEdgeLengthNearGroundMetres > 0` 且有限时启用）：某一段的
   *   **两端都贴地**（`isNearGround`：|大地高| ≤ 100 m）→ 该段的上限改用它，否则仍用
   *   `maxEdgeLengthMetres`。依据：直线弦的中点比球面低 L² / (8R)（50 公里 → 49 m、
   *   5 公里 → 0.49 m），贴在地面的线若不切细，中段会沉到影像壳以下、被地表图元的
   *   深度偏置盖不住。只有一端贴地的段（地面 → 高空）不算近地；
   * - `maxEdgeLengthMetres ≤ 0` 或非有限（`Infinity` / `NaN`）表示关闭（此时近地规则
   *   也不会单独启用）；`maxEdgeLengthNearGroundMetres ≤ 0` 或非有限 = 不启用近地
   *   规则，行为与两参调用逐位相同。
   *
   * @param positions                      归一化 ECEF 折线点（赤道半径 = 1），不会被修改
   * @param maxEdgeLengthMetres            每段的地面弧长上限（米）
   * @param maxEdgeLengthNearGroundMetres  两端都贴地的段的地面弧长上限（米），缺省 0 = 不启用
   * @returns 加密后的新数组；关闭或输入不足 2 点时**原样返回输入数组**（同一引用）
   */
  static densifyAlongSurface(
    positions: Cartesian3[],
    maxEdgeLengthMetres: number,
    maxEdgeLengthNearGroundMetres = 0,
  ): Cartesian3[] {
    // 公开入口自己把关：非有限 / ≤ 0 一律视为关闭（不走 resolveMaxEdgeLength 的
    // 「缺省 = 50 公里」——那是 fromCartesianPositions 的选项约定）。
    const maxEdgeLength =
      Number.isFinite(maxEdgeLengthMetres) && maxEdgeLengthMetres > 0 ? maxEdgeLengthMetres : 0;
    if (maxEdgeLength <= 0 || positions.length < 2) {
      return positions;
    }
    // 近地上限同理：非有限 / ≤ 0 = 不启用。
    const nearGroundLimit =
      Number.isFinite(maxEdgeLengthNearGroundMetres) && maxEdgeLengthNearGroundMetres > 0
        ? maxEdgeLengthNearGroundMetres
        : 0;
    // 大地高反算的出参整个调用只建一个（isNearGround 逐段调用两次，不逐点分配）。
    const scratch: Cartographic | undefined =
      nearGroundLimit > 0 ? new Cartographic() : undefined;

    const out: Cartesian3[] = [positions[0]];
    for (let i = 1; i < positions.length; i++) {
      const a = positions[i - 1];
      const b = positions[i];
      const ra = Cartesian3.magnitude(a);
      const rb = Cartesian3.magnitude(b);
      let steps = 1;
      const sameShell =
        ra > 1e-15 && rb > 1e-15 &&
        Math.abs(ra - rb) <= SAME_SHELL_RELATIVE_TOLERANCE * Math.max(ra, rb);
      if (sameShell) {
        const dot = Cartesian3.dot(
          PolylineGeometry._radial(a),
          PolylineGeometry._radial(b),
        );
        const angle = Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
        const arcLength = angle * ((ra + rb) / 2) * Measure.EARTH_SCALE;
        // 该段的上限：两端都贴地 → 近地上限；否则 → maxEdgeLength。连较小的上限都
        // 不超的段在两个上限下都不加密，不必做大地高反算。
        let limit = maxEdgeLength;
        if (
          nearGroundLimit > 0 &&
          arcLength > Math.min(maxEdgeLength, nearGroundLimit) &&
          isNearGround(a, scratch) &&
          isNearGround(b, scratch)
        ) {
          limit = nearGroundLimit;
        }
        if (arcLength > limit) {
          steps = Math.min(Math.ceil(arcLength / limit), MAX_DENSIFY_STEPS_PER_SEGMENT);
        }
      }
      for (let s = 1; s < steps; s++) {
        out.push(PolylineGeometry._arcPointAt(a, ra, b, rb, s / steps));
      }
      out.push(b);
    }
    return out;
  }

  /**
   * Terrain clamping pass for `heightReference: 'clampToGround'`: every
   * input vertex is snapped onto the terrain surface, and each segment is
   * densified along the great circle so the ribbon follows the terrain
   * between vertices (a straight chord would tunnel through valleys).
   *
   * Subdivision count per segment =
   *   min(4096, max(ceil(spherical angle / 2°), 32, ceil(地面弧长 / 5000)))，
   * 地面弧长 = 两端径向夹角 × 两端平均模长 × 地球半径（与默认模式
   * {@link densifyAlongSurface} 同一定义），5000 米 = `GROUND_CHORD_MAX_LENGTH_METRES`。
   * 2026-11-27 起加第三项：一段 1250 公里的贴地线原先只切 32 份 = 每份 39 公里，
   * 弦高 30 米，贴着平地画时中段同样沉到影像壳以下、盖不住地表图元的深度偏置。
   * 2026-11-28 起均匀细分之后再做一遍**探针偏差驱动的递归细分**
   * （{@link _refineClampedMidpoints}）：固定间距不管地形起伏，两个贴地点之间隔着
   * 一道山脊时直线会从山体内部穿过去；平地采样器下这一遍一个点都不加。
   * No-op when the options leave the default `'none'` mode or omit the
   * sampler; the input array is never modified.
   */
  private static _clampForTerrain(
    positions: Cartesian3[],
    options: PolylineGeometryOptions,
  ): Cartesian3[] {
    if (options.heightReference !== 'clampToGround' || !options.sampleHeight) {
      return positions;
    }
    const sample = options.sampleHeight;

    // 均匀细分的贴地点，连同各自的采样高程（从贴地点反推，见 radialHeightMetres）。
    // 采样计数含均匀细分：自适应细分与它共用每条折线的预算。
    const points: Cartesian3[] = [];
    const heights: number[] = [];
    const samples = { used: 0 };
    const clamp = (direction: Cartesian3): void => {
      const clamped = Measure.clampToTerrain(direction, sample);
      points.push(clamped);
      heights.push(radialHeightMetres(clamped.x, clamped.y, clamped.z));
      samples.used++;
    };

    clamp(positions[0]);
    for (let i = 1; i < positions.length; i++) {
      const a = positions[i - 1];
      const b = positions[i];
      const ua = PolylineGeometry._radial(a);
      const ub = PolylineGeometry._radial(b);
      const dot = Cartesian3.dot(ua, ub);
      const angle = Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
      // 每份子段的地面弧长也不超过 GROUND_CHORD_MAX_LENGTH_METRES（安全阀与默认模式同一个）。
      const groundArcMetres =
        angle * ((Cartesian3.magnitude(a) + Cartesian3.magnitude(b)) / 2) * Measure.EARTH_SCALE;
      const steps = Math.min(
        Math.max(
          Math.ceil((angle * 180 / Math.PI) / DENSIFY_STEP_DEG),
          MIN_SUBDIVISIONS,
          Math.ceil(groundArcMetres / GROUND_CHORD_MAX_LENGTH_METRES),
        ),
        MAX_DENSIFY_STEPS_PER_SEGMENT,
      );
      const sinAngle = Math.sin(angle);
      if (sinAngle < 1e-12 || steps <= 1) {
        // Degenerate arc: slerp falls back to a plain lerp + normalize.
        for (let s = 1; s < steps; s++) {
          const t = s / steps;
          clamp(new Cartesian3(
            ua.x + (ub.x - ua.x) * t,
            ua.y + (ub.y - ua.y) * t,
            ua.z + (ub.z - ua.z) * t,
          ));
        }
      } else {
        // Slerp on the unit sphere: (sin((1-t)ω)a + sin(tω)b) / sin(ω).
        for (let s = 1; s < steps; s++) {
          const t = s / steps;
          const k0 = Math.sin((1 - t) * angle) / sinAngle;
          const k1 = Math.sin(t * angle) / sinAngle;
          clamp(new Cartesian3(
            ua.x * k0 + ub.x * k1,
            ua.y * k0 + ub.y * k1,
            ua.z * k0 + ub.z * k1,
          ));
        }
      }
      clamp(b);
    }

    // 均匀细分就把采样预算用完（米制坐标误传之类）：不再自适应细分。
    if (samples.used >= CLAMP_MAX_SAMPLES) {
      return points;
    }
    return PolylineGeometry._refineClampedMidpoints(
      points,
      heights,
      sample,
      options.clampDeviationMetres ?? CLAMP_DEVIATION_METRES,
      options.clampMinSegmentMetres ?? CLAMP_MIN_SEGMENT_METRES,
      options.clampTimeBudgetMs ?? CLAMP_TIME_BUDGET_MS,
      samples,
    );
  }

  /**
   * 贴地折线的自适应细分（2026-11-28，`heightReference: 'clampToGround'`；第三轮起判据
   * 从单个中点探针扩到 3 个探针）。
   *
   * 大白话：对均匀细分后的每一对相邻贴地点 a、b（高程 ha、hb 已知），在段上
   * t = 0.25（四分点）、0.5（中点）、0.75（四分之三点）三处各取球面 slerp 点贴地采样，
   * 看该处地形高程与「两端高程的线性插值 (1−t)·ha + t·hb」差多少；**任一处**超过阈值
   * 就在中点处一分为二，对 (a, m)、(m, b) 递归；三处都不超则这段保持原样。只测中点
   * 保证不了整段弦的最大偏差——四分点处可以比中点大（独立检查在真机找到的线比渲染面
   * 低 0.7 米的点就是这类），三处都压到阈值内，平滑地形下整段最大偏差就落在阈值附近。
   *
   * - 停止条件（任一满足即不再细分）：3 个探针偏差都 ≤ 阈值；段的地面长度 ≤ 最小段长；
   *   递归深度 ≥ {@link CLAMP_MAX_DEPTH}（相对均匀子段计）；采样预算（整条折线
   *   {@link CLAMP_MAX_SAMPLES} 次采样器调用，含均匀细分）用完；墙钟时间达到
   *   `timeBudgetMs`（每 {@link CLAMP_TIME_CHECK_INTERVAL} 次探针读一次时钟）——都保留
   *   较粗的结果；
   * - 采样顺序「中点优先」，探针不浪费：中点已超阈 → 直接二分，不再采四分点（两个
   *   子段各采自己的中点，恰是原段的四分点）；中点未超 → 再采两个四分点，若因此二分，
   *   两个四分点作为子段的**中点探针随段携带**（子段不再采中点）。每次二分恰好 3 次采样，
   *   与单探针时相同；平地（采样器返回常量）三处偏差恒为 0，一个点都不加；
   * - 端点高程随点传递、探针只采一次；深度优先、按线序输出：预算中途用完时，后面的
   *   段保持均匀细分的粗度。
   * - 探针 = 两端径向单位向量 slerp 的方向再贴地（与均匀细分同一公式），加密点仍在这段
   *   的大圆弧上。
   *
   * @param points            均匀细分后的贴地点（不会被修改）
   * @param heights           各点的采样高程（米），与 `points` 一一对应
   * @param sample            地形采样器
   * @param deviationMetres   探针偏差阈值（米）；`Infinity` / `NaN` 永不超阈
   * @param minSegmentMetres  不再细分的最小段地面长度（米）
   * @param timeBudgetMs      细分的墙钟时间上限（毫秒）；`Infinity` / `NaN` 关闭，`0` = 不细分
   * @param samples           采样计数（已用次数；本函数每次采样加一），上限 CLAMP_MAX_SAMPLES
   * @returns 细分后的点列；一个点都没插入时原样返回 `points`
   */
  private static _refineClampedMidpoints(
    points: Cartesian3[],
    heights: number[],
    sample: (lon: number, lat: number) => number,
    deviationMetres: number,
    minSegmentMetres: number,
    timeBudgetMs: number,
    samples: { used: number },
  ): Cartesian3[] {
    const out: Cartesian3[] = [points[0]];
    let inserted = false;

    // 墙钟时间上限：进入细分时开始计时，每 CLAMP_TIME_CHECK_INTERVAL 次探针读一次时钟；
    // 已用时间达到上限后探针一律按「不细分」处理（与采样预算并行，谁先到谁停）。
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

    /** 段上一个已采样的探针：贴地点与它的采样高程。 */
    interface Probe {
      point: Cartesian3;
      height: number;
    }

    /**
     * (a → b) 之间按需插入细网点（不含 a、b 本身），按线序追加到 out。`mid` 是父段
     * 二分时留给本段的中点探针（父段的四分点，已采样），没有则本段自己采。
     */
    const refine = (a: Cartesian3, ha: number, b: Cartesian3, hb: number, depth: number, mid: Probe | undefined): void => {
      if (depth >= CLAMP_MAX_DEPTH || samples.used >= CLAMP_MAX_SAMPLES) {
        return;
      }
      const ua = PolylineGeometry._radial(a);
      const ub = PolylineGeometry._radial(b);
      const dot = Cartesian3.dot(ua, ub);
      const angle = Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
      const ra = Cartesian3.magnitude(a);
      const rb = Cartesian3.magnitude(b);
      // 地面长度与均匀细分同一定义：径向夹角 × 平均模长 × 地球半径。
      if (!(angle * ((ra + rb) / 2) * Measure.EARTH_SCALE > minSegmentMetres)) {
        return;
      }
      const sinAngle = Math.sin(angle);
      if (sinAngle < 1e-12) {
        return; // 退化弧（两端重合，上面的长度判定本该已排除）
      }
      /** 段上参数 t 处的探针（slerp 方向贴地采样一次）；预算 / 时间用完返回 undefined。 */
      const probe = (t: number): Probe | undefined => {
        if (samples.used >= CLAMP_MAX_SAMPLES || timeExceeded()) {
          return undefined;
        }
        const k0 = Math.sin((1 - t) * angle) / sinAngle;
        const k1 = Math.sin(t * angle) / sinAngle;
        const point = Measure.clampToTerrain(new Cartesian3(
          ua.x * k0 + ub.x * k1,
          ua.y * k0 + ub.y * k1,
          ua.z * k0 + ub.z * k1,
        ), sample);
        samples.used++;
        return { point, height: radialHeightMetres(point.x, point.y, point.z) };
      };

      const m = mid ?? probe(0.5);
      if (m === undefined) {
        return; // 预算 / 时间用完：按不细分处理
      }
      let exceeds = Math.abs(m.height - (ha + hb) / 2) > deviationMetres;
      let quarter: Probe | undefined;
      let threeQuarters: Probe | undefined;
      if (!exceeds) {
        quarter = probe(0.25);
        threeQuarters = probe(0.75);
        if (quarter === undefined || threeQuarters === undefined) {
          return; // 预算 / 时间用完：按不细分处理
        }
        exceeds =
          Math.abs(quarter.height - (0.75 * ha + 0.25 * hb)) > deviationMetres ||
          Math.abs(threeQuarters.height - (0.25 * ha + 0.75 * hb)) > deviationMetres;
      }
      if (!exceeds) {
        return;
      }
      // 二分：两个四分点（若已采样）成为子段的中点探针。
      refine(a, ha, m.point, m.height, depth + 1, quarter);
      out.push(m.point);
      refine(m.point, m.height, b, hb, depth + 1, threeQuarters);
      inserted = true;
    };

    for (let i = 1; i < points.length; i++) {
      refine(points[i - 1], heights[i - 1], points[i], heights[i], 0, undefined);
      out.push(points[i]);
    }
    return inserted ? out : points;
  }

  /**
   * 默认模式的沿弧加密（`maxEdgeLength`）：贴地模式已在 {@link _clampForTerrain} 里按
   * 「每段 ≥ 32 步 / 每步 ≤ 2° / 每份 ≤ 5 公里」加密，这里直接跳过以保持现状；其余
   * 情形交给 {@link densifyAlongSurface}（规则见那里）：
   * - 未传 `maxEdgeLength`（缺省）：上限 50 公里，并启用近地规则——两端都贴地的段
   *   改用 5 公里（`GROUND_CHORD_MAX_LENGTH_METRES`）；
   * - 显式传了值（含 0 关闭）：只按显式值，**不启用近地规则**（用户的显式选择优先）。
   * 关闭或输入不足 2 点时原样返回输入数组，所以关闭时输出逐位不变。
   */
  private static _densifyByMaxEdge(
    positions: Cartesian3[],
    options: PolylineGeometryOptions,
  ): Cartesian3[] {
    if (options.heightReference === 'clampToGround' && options.sampleHeight) {
      return positions;
    }
    if (options.maxEdgeLength === undefined) {
      return PolylineGeometry.densifyAlongSurface(
        positions,
        DEFAULT_MAX_EDGE_LENGTH,
        GROUND_CHORD_MAX_LENGTH_METRES,
      );
    }
    return PolylineGeometry.densifyAlongSurface(
      positions,
      resolveMaxEdgeLength(options.maxEdgeLength),
    );
  }

  /**
   * 段 (a → b) 上参数 t 处的加密点：两端径向单位向量 slerp 的方向 × 线性插值
   * 半径（t = 0.5 时即「slerp 中点方向 × 平均半径」）。`ra`、`rb` 为两端的模长。
   *
   * - ω ≈ 0（两端同向）：slerp 退化，lerp 后归一化；
   * - 近似对跖（dot ≤ −1 + 1e-9）：slerp 无定义，lerp 后归一化；
   * - lerp 仍为零向量（严格对跖且 t = 0.5）：取垂直于 a 径向的任一单位方向
   *   （对跖两点间任一大圆弧的中点），避免除零产生 NaN。
   */
  private static _arcPointAt(
    a: Cartesian3,
    ra: number,
    b: Cartesian3,
    rb: number,
    t: number,
  ): Cartesian3 {
    const ua = PolylineGeometry._radial(a);
    const ub = PolylineGeometry._radial(b);
    const dot = Cartesian3.dot(ua, ub);
    const angle = Math.acos(dot < -1 ? -1 : dot > 1 ? 1 : dot);
    const sinAngle = Math.sin(angle);

    let dx: number;
    let dy: number;
    let dz: number;
    if (dot > -1 + ANTIPODAL_EPSILON && sinAngle >= 1e-12) {
      // Slerp on the unit sphere: (sin((1-t)ω)a + sin(tω)b) / sin(ω).
      const k0 = Math.sin((1 - t) * angle) / sinAngle;
      const k1 = Math.sin(t * angle) / sinAngle;
      dx = ua.x * k0 + ub.x * k1;
      dy = ua.y * k0 + ub.y * k1;
      dz = ua.z * k0 + ub.z * k1;
    } else {
      // 退化弧（两端同向，或近似对跖）：lerp 后归一化。
      dx = ua.x + (ub.x - ua.x) * t;
      dy = ua.y + (ub.y - ua.y) * t;
      dz = ua.z + (ub.z - ua.z) * t;
    }

    let len = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (len < 1e-12) {
      // 严格对跖：叉乘与 ua 最不平行的坐标轴，得到垂直于 ua 的单位方向。
      const absX = Math.abs(ua.x);
      const absY = Math.abs(ua.y);
      const absZ = Math.abs(ua.z);
      if (absX <= absY && absX <= absZ) {
        dx = 0; dy = ua.z; dz = -ua.y;
      } else if (absY <= absZ) {
        dx = -ua.z; dy = 0; dz = ua.x;
      } else {
        dx = ua.y; dy = -ua.x; dz = 0;
      }
      len = Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    const k = (ra + (rb - ra) * t) / len;
    return new Cartesian3(dx * k, dy * k, dz * k);
  }

  /**
   * Offset a position sideways: p + side * amount.
   */
  private static _offset(position: Cartesian3, side: Cartesian3, amount: number): Cartesian3 {
    return new Cartesian3(
      position.x + side.x * amount,
      position.y + side.y * amount,
      position.z + side.z * amount
    );
  }

  /**
   * Per-point unit tangents: end points use the single adjacent segment,
   * interior points use the normalized average of adjacent segments
   * (miter approximation). Falls back to the outgoing segment when adjacent
   * segments reverse direction (the average collapses to zero).
   */
  private static _computeTangents(positions: Cartesian3[]): Cartesian3[] {
    const n = positions.length;

    // Raw segment directions, reusing neighbours when a segment is degenerate.
    const segmentDirs: Array<Cartesian3 | undefined> = new Array(n - 1);
    for (let i = 0; i < n - 1; i++) {
      const diff = Cartesian3.subtract(positions[i + 1], positions[i], new Cartesian3());
      if (Cartesian3.magnitudeSquared(diff) < DEGENERATE_EPSILON_SQ) {
        segmentDirs[i] = undefined;
      } else {
        segmentDirs[i] = Cartesian3.normalize(diff, new Cartesian3());
      }
    }

    const firstValid = (from: number, step: number): Cartesian3 | undefined => {
      let i = from;
      while (i >= 0 && i < n - 1) {
        if (segmentDirs[i]) return segmentDirs[i];
        i += step;
      }
      return undefined;
    };

    const first = firstValid(0, 1);
    if (!first) return []; // All segments degenerate.

    const tangents: Cartesian3[] = new Array(n);
    for (let i = 0; i < n; i++) {
      const prev = firstValid(i - 1, -1) ?? first;
      const next = firstValid(i, 1) ?? prev;

      const sum = Cartesian3.add(prev, next, new Cartesian3());
      if (Cartesian3.magnitudeSquared(sum) < DEGENERATE_EPSILON_SQ) {
        tangents[i] = next; // Sharp reversal: use the outgoing segment.
      } else {
        tangents[i] = Cartesian3.normalize(sum, new Cartesian3());
      }
    }
    return tangents;
  }

  /**
   * Unit side vector in the surface tangent plane, perpendicular to the
   * segment tangent: side = normalize(cross(tangent, radial)). When the
   * tangent is parallel to the radial (line pointing straight up), fall
   * back to an arbitrary perpendicular in 3D.
   */
  private static _computeSide(position: Cartesian3, tangent: Cartesian3): Cartesian3 {
    const radial = PolylineGeometry._radial(position);
    const cross = Cartesian3.cross(tangent, radial, new Cartesian3());
    const lenSq = Cartesian3.magnitudeSquared(cross);
    if (lenSq < 1e-12) {
      // Degenerate: pick the world axis least aligned with the tangent.
      const tx = Math.abs(tangent.x);
      const ty = Math.abs(tangent.y);
      const tz = Math.abs(tangent.z);
      const axis = tx <= ty && tx <= tz ? Cartesian3.UNIT_X : ty <= tz ? Cartesian3.UNIT_Y : Cartesian3.UNIT_Z;
      return Cartesian3.normalize(Cartesian3.cross(tangent, axis, new Cartesian3()), new Cartesian3());
    }
    return Cartesian3.normalize(cross, new Cartesian3());
  }

  /**
   * Unit radial (outward surface) direction at a position.
   */
  private static _radial(position: Cartesian3): Cartesian3 {
    const lenSq = Cartesian3.magnitudeSquared(position);
    if (lenSq < 1e-20) {
      return Cartesian3.UNIT_Z.clone();
    }
    return Cartesian3.multiplyByScalar(position, 1 / Math.sqrt(lenSq), new Cartesian3());
  }
}

export default PolylineGeometry;
