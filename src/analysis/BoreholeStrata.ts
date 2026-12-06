/**
 * BoreholeStrata — 钻孔地层 → 逐层拉伸体描述（确定性纯函数，无 GPU / DOM 依赖；入参非法抛错）。
 *
 * 给定若干钻孔（经纬度 + 逐层「层名 / 顶底埋深 m / 岩性颜色」），每口井每一层输出一个可直接喂
 * `ExtrudedGeometry.create({ ring, heightM, baseHeightM, flattened: true })` 的描述：
 * - `ring`：以井位为心、`radiusM` 为半径的正 n 边形（经纬度，度；东向 / 北向偏移按该纬度的
 *   每度米数换算，`111320·cos(lat)` / `110574`，与 89 / 123 页同一常数）；
 * - `baseHeightM` = 地面高程 − 层底埋深，`heightM` = 层厚（= 层底 − 层顶）。**注意 `heightM` 是拉伸
 *   高度（层厚），不是顶板高程**；顶板高程 = `baseHeightM + heightM`。
 *
 * 可选的地层倾角 `dipDeg` / 倾向 `dipAzimuthDeg`：把所有层界视为一张平面，沿倾向每米下降
 * tan(dip) 米。于是钻孔 b 处某层层顶埋深 = 表列埋深 + s_b·tan(dip)，s_b 为该井相对井网中心沿倾向
 * 的水平投影（m，下倾方向为正）。**按地表截断**：地面（埋深 0）既是表层顶板也是侵蚀面——层底高于地面
 * 的层（上倾侧）省略不出柱，最上面留存的那层顶板 = 地面、厚度被截短；完全在地下的层上下界同步平移、
 * **层厚守恒**。倾角 0 时输出与表列逐项相同。
 *
 * @example
 * ```ts
 * const cols = buildStrataColumns(BOREHOLES, 5, { dipDeg: 6, dipAzimuthDeg: 135 });
 * for (const c of cols) {
 *   const g = ExtrudedGeometry.create({ ring: c.ring, heightM: c.heightM, baseHeightM: c.baseHeightM, flattened: true });
 * }
 * ```
 */
export interface LonLatPoint {
  lon: number;
  lat: number;
}

/** 一个地层分层（埋深为正，自地面起算）。 */
export interface Stratum {
  /** 层名（图例文字）。 */
  name: string;
  /** 层顶埋深（m，≥ 0）。 */
  topM: number;
  /** 层底埋深（m，> topM）。 */
  bottomM: number;
  /** 岩性颜色，线性 RGB 各分量 0–1。 */
  color: readonly [number, number, number];
  /** 岩性描述（可选，弹出地层表用）。 */
  lithology?: string;
}

/** 一口钻孔。 */
export interface Borehole {
  id: string;
  lon: number;
  lat: number;
  /** 地面高程（m，缺省 0 = 椭球面）。 */
  groundHeightM?: number;
  /** 自上而下连续的分层：第一层 topM = 0，每层 topM = 上一层 bottomM。 */
  strata: readonly Stratum[];
  /** 地表以上套管高度（m，缺省 0；仅作描述，供页面建套管柱）。 */
  casingHeightM?: number;
}

/** {@link buildStrataColumns} 选项。 */
export interface StrataColumnOptions {
  /** 正 n 边形边数（3–128，缺省 12）。 */
  segments?: number;
  /** 地层倾角（°，0–60，缺省 0 = 水平）。 */
  dipDeg?: number;
  /** 倾向（°，自北顺时针，缺省 0）。仅 dipDeg > 0 时有效。 */
  dipAzimuthDeg?: number;
}

/** 一口井的一层 → 一个拉伸体描述。 */
export interface StrataColumn {
  boreholeId: string;
  /** 井序号（入参下标）。 */
  boreholeIndex: number;
  /** 层序号（自上而下，0 起）。 */
  stratumIndex: number;
  name: string;
  lithology: string;
  topDepthM: number;
  bottomDepthM: number;
  /** 层厚（m）= bottomDepthM − topDepthM = `heightM`（被地表截断的层短于表列厚度）。 */
  thicknessM: number;
  /** 表列原层厚（m，未截断）。 */
  tableThicknessM: number;
  /** 正 n 边形环（经纬度，度；不闭合）。 */
  ring: LonLatPoint[];
  /** 拉伸体底高程（m）= 地面高程 − 层底埋深。 */
  baseHeightM: number;
  /** 拉伸高度（m）= 层厚。 */
  heightM: number;
  color: readonly [number, number, number];
  /** 井位。 */
  center: LonLatPoint;
  /** 该层层中高程（m，拾取 / 标注用）。 */
  midHeightM: number;
}

/** 套管柱描述（地表以上一段 + 埋入地下 2 m 防悬空）。 */
export interface CasingColumn {
  boreholeId: string;
  boreholeIndex: number;
  ring: LonLatPoint[];
  baseHeightM: number;
  heightM: number;
  center: LonLatPoint;
  /** 井口高程（m）。 */
  topHeightM: number;
}

export const DEFAULT_SEGMENTS = 12;
/** 每度纬度米数（WGS84 平均）。 */
export const M_PER_DEG_LAT = 110574;
/** 每度经度米数（赤道；乘 cos(lat)）。 */
export const M_PER_DEG_LON_EQUATOR = 111320;
/** 套管埋入地下的深度（m）。 */
export const CASING_EMBED_M = 2;

function finite(name: string, v: number, min: number, max: number, minInclusive = true): number {
  if (typeof v !== 'number') throw new TypeError(`BoreholeStrata: ${name} 须为数字，收到 ${typeof v}`);
  if (!Number.isFinite(v)) throw new RangeError(`BoreholeStrata: ${name} 须为有限数，收到 ${v}`);
  const below = minInclusive ? v < min : v <= min;
  if (below || v > max) throw new RangeError(`BoreholeStrata: ${name} 须在 [${min}, ${max}]${minInclusive ? '' : '（不含下界）'}，收到 ${v}`);
  return v;
}

/** 某纬度每度经度的米数。 */
export function metersPerDegLon(latDeg: number): number {
  return M_PER_DEG_LON_EQUATOR * Math.cos((latDeg * Math.PI) / 180);
}

/** 某井位处 `radiusM` 为半径的正 `segments` 边形环（经纬度，度；不闭合，逆时针）。 */
export function boreholeRing(center: LonLatPoint, radiusM: number, segments: number = DEFAULT_SEGMENTS): LonLatPoint[] {
  if (!center || typeof center !== 'object') throw new TypeError('BoreholeStrata: center 不能为空');
  const lon = finite('center.lon', center.lon, -180, 180);
  const lat = finite('center.lat', center.lat, -90, 90);
  const r = finite('radiusM', radiusM, 1e-6, 1e5, false);
  if (!Number.isInteger(segments) || segments < 3 || segments > 128) {
    throw new RangeError(`BoreholeStrata: segments 须为 3–128 的整数，收到 ${segments}`);
  }
  const mLon = metersPerDegLon(lat);
  const ring: LonLatPoint[] = [];
  for (let i = 0; i < segments; i++) {
    const a = (2 * Math.PI * i) / segments;
    ring.push({ lon: lon + (r * Math.cos(a)) / mLon, lat: lat + (r * Math.sin(a)) / M_PER_DEG_LAT });
  }
  return ring;
}

/** `Array.isArray` 会把 readonly 数组窄化成 `any[]`，这里保留 readonly unknown[] 以免元素类型丢失。 */
function isReadonlyArray(x: unknown): x is readonly unknown[] {
  return Array.isArray(x);
}

/** 校验钻孔列表（结构 / 数值 / 分层连续性）；非法抛错。 */
export function validateBoreholes(boreholes: readonly Borehole[]): void {
  if (!isReadonlyArray(boreholes) || boreholes.length === 0) throw new TypeError('BoreholeStrata: boreholes 须为非空数组');
  const list = boreholes as readonly Borehole[];
  const ids = new Set<string>();
  list.forEach((b, bi) => {
    if (!b || typeof b !== 'object') throw new TypeError(`BoreholeStrata: boreholes[${bi}] 须为对象`);
    if (typeof b.id !== 'string' || b.id.length === 0) throw new TypeError(`BoreholeStrata: boreholes[${bi}].id 须为非空字符串`);
    if (ids.has(b.id)) throw new RangeError(`BoreholeStrata: 钻孔 id 重复：${b.id}`);
    ids.add(b.id);
    finite(`boreholes[${bi}].lon`, b.lon, -180, 180);
    finite(`boreholes[${bi}].lat`, b.lat, -90, 90);
    if (b.groundHeightM !== undefined) finite(`boreholes[${bi}].groundHeightM`, b.groundHeightM, -1e4, 1e5);
    if (b.casingHeightM !== undefined) finite(`boreholes[${bi}].casingHeightM`, b.casingHeightM, 0, 1e4);
    const strata = b.strata;
    if (!isReadonlyArray(strata) || strata.length === 0) throw new TypeError(`BoreholeStrata: ${b.id}.strata 须为非空数组`);
    let prevBottom = 0;
    (strata as readonly Stratum[]).forEach((s, si) => {
      const n = `${b.id}.strata[${si}]`;
      if (!s || typeof s !== 'object') throw new TypeError(`BoreholeStrata: ${n} 须为对象`);
      if (typeof s.name !== 'string' || s.name.length === 0) throw new TypeError(`BoreholeStrata: ${n}.name 须为非空字符串`);
      const top = finite(`${n}.topM`, s.topM, 0, 1e5);
      const bottom = finite(`${n}.bottomM`, s.bottomM, 0, 1e5, false);
      if (bottom <= top) throw new RangeError(`BoreholeStrata: ${n}.bottomM ${bottom} 须大于 topM ${top}`);
      if (Math.abs(top - prevBottom) > 1e-9) {
        throw new RangeError(`BoreholeStrata: ${n}.topM ${top} 须等于上一层 bottomM ${prevBottom}（分层须自 0 起连续）`);
      }
      if (!isReadonlyArray(s.color) || s.color.length !== 3) throw new TypeError(`BoreholeStrata: ${n}.color 须为 [r, g, b]`);
      for (let c = 0; c < 3; c++) finite(`${n}.color[${c}]`, s.color[c], 0, 1);
      prevBottom = bottom;
    });
  });
}

/** 井网中心（经纬度算术平均）。 */
export function boreholesCentroid(boreholes: readonly Borehole[]): LonLatPoint {
  if (!isReadonlyArray(boreholes) || boreholes.length === 0) throw new TypeError('BoreholeStrata: boreholes 须为非空数组');
  let lon = 0;
  let lat = 0;
  for (const b of boreholes) { lon += b.lon; lat += b.lat; }
  return { lon: lon / boreholes.length, lat: lat / boreholes.length };
}

/** 钻孔在局部 ENU 里的位置（m：东向、北向，相对 `origin`）。 */
export function boreholeLocalOffset(borehole: LonLatPoint, origin: LonLatPoint): { eastM: number; northM: number } {
  const mLon = metersPerDegLon(origin.lat);
  return { eastM: (borehole.lon - origin.lon) * mLon, northM: (borehole.lat - origin.lat) * M_PER_DEG_LAT };
}

/**
 * 钻孔地层 → 逐层拉伸体描述。`options.dipDeg > 0` 时层界沿倾向 `dipAzimuthDeg` 下倾，并按地表截断：
 * 层底高于地面的层（上倾侧）省略不出柱；最上面留存的那层顶板 = 地面（厚度被截短）；完全在地下的层层厚守恒。
 * 返回顺序：按井序、层序（`stratumIndex` 仍是表列层序，被省略的层不出现）。
 */
export function buildStrataColumns(boreholes: readonly Borehole[], radiusM: number, options?: StrataColumnOptions): StrataColumn[] {
  validateBoreholes(boreholes);
  const o = options ?? {};
  const segments = o.segments ?? DEFAULT_SEGMENTS;
  const dipDeg = finite('options.dipDeg', o.dipDeg ?? 0, 0, 60);
  const dipAz = finite('options.dipAzimuthDeg', o.dipAzimuthDeg ?? 0, 0, 360);
  const tanDip = Math.tan((dipDeg * Math.PI) / 180);
  const azRad = (dipAz * Math.PI) / 180;
  const origin = boreholesCentroid(boreholes);
  const out: StrataColumn[] = [];
  boreholes.forEach((b, bi) => {
    const ground = b.groundHeightM ?? 0;
    const ring = boreholeRing(b, radiusM, segments);
    const { eastM, northM } = boreholeLocalOffset(b, origin);
    // 沿倾向的水平投影（下倾为正）；az 自北顺时针：北向分量 cos(az)、东向分量 sin(az)
    const s = tanDip > 0 ? eastM * Math.sin(azRad) + northM * Math.cos(azRad) : 0;
    const shift = s * tanDip;
    b.strata.forEach((st, si) => {
      // Boundaries below the surface dip by `shift`; the ground itself (depth 0) is the surface and never
      // dips, and it is also the erosional truncation: anything that would lie above it is simply gone.
      // So every layer is clipped to depth >= 0, and a layer whose bottom is at/above the ground (updip
      // side) is omitted. The topmost surviving layer is exposed at the ground (top = 0, clipped
      // thickness); layers fully below ground keep their table thickness.
      const topRaw = si === 0 ? 0 : st.topM + shift;
      const bottomDepth = st.bottomM + shift;
      if (!(bottomDepth > 0)) return;
      const topDepth = Math.max(0, topRaw);
      const baseHeightM = ground - bottomDepth;
      out.push({
        boreholeId: b.id,
        boreholeIndex: bi,
        stratumIndex: si,
        name: st.name,
        lithology: st.lithology ?? '',
        topDepthM: topDepth,
        bottomDepthM: bottomDepth,
        thicknessM: bottomDepth - topDepth,
        /** 表列原层厚（m）；被地表截断的层 thicknessM < tableThicknessM。 */
        tableThicknessM: st.bottomM - st.topM,
        ring: ring.map((p) => ({ lon: p.lon, lat: p.lat })),
        baseHeightM,
        heightM: bottomDepth - topDepth,
        color: [st.color[0], st.color[1], st.color[2]],
        center: { lon: b.lon, lat: b.lat },
        midHeightM: ground - 0.5 * (topDepth + bottomDepth),
      });
    });
  });
  return out;
}

/**
 * 套管柱（每井一根）：自地面下 {@link CASING_EMBED_M} 起到地面上 `casingHeightM`（缺省取 6 m）。
 * `casingRadiusM` 缺省为地层柱半径的 0.25。
 */
export function buildCasingColumns(boreholes: readonly Borehole[], radiusM: number, casingRadiusM?: number, casingHeightM = 6): CasingColumn[] {
  validateBoreholes(boreholes);
  const r = finite('radiusM', radiusM, 1e-6, 1e5, false);
  const cr = casingRadiusM === undefined ? r * 0.25 : finite('casingRadiusM', casingRadiusM, 1e-6, 1e5, false);
  const h = finite('casingHeightM', casingHeightM, 0, 1e4);
  return boreholes.map((b, bi) => {
    const ground = b.groundHeightM ?? 0;
    const top = ground + (b.casingHeightM ?? h);
    return {
      boreholeId: b.id,
      boreholeIndex: bi,
      ring: boreholeRing(b, cr, DEFAULT_SEGMENTS),
      baseHeightM: ground - CASING_EMBED_M,
      heightM: top - (ground - CASING_EMBED_M),
      center: { lon: b.lon, lat: b.lat },
      topHeightM: top,
    };
  });
}

/** 图例：按层名去重（首现顺序），给颜色与出现井数 / 埋深范围。 */
export interface StrataLegendItem {
  name: string;
  color: readonly [number, number, number];
  wells: number;
  minTopDepthM: number;
  maxBottomDepthM: number;
}

export function strataLegend(boreholes: readonly Borehole[]): StrataLegendItem[] {
  validateBoreholes(boreholes);
  const items = new Map<string, StrataLegendItem>();
  for (const b of boreholes) {
    const seen = new Set<string>();
    for (const s of b.strata) {
      let it = items.get(s.name);
      if (!it) {
        it = { name: s.name, color: [s.color[0], s.color[1], s.color[2]], wells: 0, minTopDepthM: s.topM, maxBottomDepthM: s.bottomM };
        items.set(s.name, it);
      }
      if (!seen.has(s.name)) { seen.add(s.name); it.wells++; }
      it.minTopDepthM = Math.min(it.minTopDepthM, s.topM);
      it.maxBottomDepthM = Math.max(it.maxBottomDepthM, s.bottomM);
    }
  }
  return Array.from(items.values());
}

/** 最近井（按地表距离，m）；返回 `{ index, distanceM }`，无井 = null。 */
export function nearestBorehole(boreholes: readonly Borehole[], lon: number, lat: number): { index: number; distanceM: number } | null {
  if (!isReadonlyArray(boreholes) || boreholes.length === 0) return null;
  const lon0 = finite('lon', lon, -180, 180);
  const lat0 = finite('lat', lat, -90, 90);
  const mLon = metersPerDegLon(lat0);
  let best = -1;
  let bestD = Number.POSITIVE_INFINITY;
  boreholes.forEach((b, i) => {
    const de = (b.lon - lon0) * mLon;
    const dn = (b.lat - lat0) * M_PER_DEG_LAT;
    const d = Math.hypot(de, dn);
    if (d < bestD) { bestD = d; best = i; }
  });
  return best < 0 ? null : { index: best, distanceM: bestD };
}

export default {
  DEFAULT_SEGMENTS,
  M_PER_DEG_LAT,
  M_PER_DEG_LON_EQUATOR,
  CASING_EMBED_M,
  metersPerDegLon,
  boreholeRing,
  validateBoreholes,
  boreholesCentroid,
  boreholeLocalOffset,
  buildStrataColumns,
  buildCasingColumns,
  strataLegend,
  nearestBorehole,
};
