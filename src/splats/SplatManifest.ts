// SplatManifest：分块 manifest 的解析 / 校验 / 序列化（同步纯函数，无 fetch、无 DOM）。
//
// schema（设计稿 §2.2）：
//   {
//     format: 'cesiumgpu-splat-tiles',
//     version: 1,
//     source: { format: 'ply' | 'spz', coordinateSystem: null | 'RUB' | 'RDF', shDegree: 0..4 },
//     bounds: { center: [x, y, z], radius },
//     tiles: [{ id, url, count, center: [x, y, z], radius, bbox?, level?, morton? }],
//     totalCount?,   // 可选；给出时须等于 Σtiles.count
//     generator?     // 可选透传对象（工具信息）
//   }
// center / radius / bbox 都是源数据坐标系（与 modelMatrix 同系）。
// 所有错误统一前缀 `SplatManifest: `；校验通过后输出「归一化」对象（只含已知字段、level 缺省 0）。
// 块 url 相对 manifest URL 解析用 resolveChunkUrl（标准 URL 解析：绝对/根相对/纯相对三分支，
// 纯相对分支按 baseUrl / document.baseURI 解析，保住页面目录前缀）。

import type { SplatBounds, SplatTileDescriptor } from './SplatTiles';
import type { SplatShDegree } from './SplatData';

/** manifest 格式标识（严格相等校验）。 */
export const SPLAT_MANIFEST_FORMAT = 'cesiumgpu-splat-tiles';
/** manifest 版本（当前仅支持 1）。 */
export const SPLAT_MANIFEST_VERSION = 1;
/** tiles 数组长度上限（超过即拒绝）。 */
export const SPLAT_MANIFEST_MAX_TILES = 65_536;

/** manifest 的 source 段。 */
export interface SplatManifestSource {
  /** 块文件格式。 */
  format: 'ply' | 'spz';
  /** 源数据坐标系（null = PLY 缺省 RDF 口径；SPZ 记录 'RUB' / 'RDF'）。 */
  coordinateSystem: 'RUB' | 'RDF' | null;
  /** 块文件内的 SH 阶数（0..4）。 */
  shDegree: SplatShDegree;
}

/** manifest 的 bounds 段（源数据坐标系包围球）。 */
export interface SplatManifestBounds {
  center: readonly [number, number, number];
  radius: number;
}

/** manifest 单块条目：{@link SplatTileDescriptor} + 必填 url（+ 可选 morton 码）。 */
export interface SplatManifestTile extends SplatTileDescriptor {
  /** 块文件 URL（相对 manifest URL；用 {@link resolveChunkUrl} 解析）。 */
  url: string;
  /** 可选 Morton 码（工具标注装箱顺序）。 */
  morton?: number;
}

/** 解析并校验后的 manifest（归一化：只含已知字段，level 已补缺省 0）。 */
export interface SplatManifest {
  format: typeof SPLAT_MANIFEST_FORMAT;
  version: number;
  source: SplatManifestSource;
  bounds: SplatManifestBounds;
  tiles: SplatManifestTile[];
  /** 可选总数（给出时已校验等于 Σtiles.count）。 */
  totalCount?: number;
  /** 可选透传对象（工具信息，不参与校验语义）。 */
  generator?: Record<string, unknown>;
}

/** serializeSplatManifest 选项。 */
export interface SplatManifestSerializeOptions {
  /** 缩进：true = 2 空格；false = 紧凑单行；数字 = 该空格数（0..10）。缺省 2 空格。 */
  pretty?: boolean | number;
}

function fail(message: string): never {
  throw new Error(`SplatManifest: ${message}`);
}

function show(v: unknown): string {
  if (typeof v === 'string') return JSON.stringify(v);
  if (typeof v === 'number' || typeof v === 'boolean') return String(v);
  if (v === null || v === undefined) return String(v);
  if (Array.isArray(v)) return `数组(${v.length})`;
  return typeof v;
}

function asRecord(v: unknown): Record<string, unknown> | null {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return null;
  return v as Record<string, unknown>;
}

function asFinite(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function asVec3(v: unknown): readonly [number, number, number] | null {
  if (!Array.isArray(v) || v.length !== 3) return null;
  const x = asFinite(v[0]);
  const y = asFinite(v[1]);
  const z = asFinite(v[2]);
  if (x === null || y === null || z === null) return null;
  return [x, y, z];
}

function asNonEmptyString(v: unknown): string | null {
  return typeof v === 'string' && v.length > 0 ? v : null;
}

function asPositiveCount(v: unknown): number | null {
  return typeof v === 'number' && Number.isSafeInteger(v) && v >= 1 ? v : null;
}

function asUint(v: unknown, label: string): number {
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) {
    fail(`${label} 须为非负安全整数，实际 ${show(v)}`);
  }
  return v;
}

function parseBbox(v: unknown, label: string): SplatBounds {
  const rec = asRecord(v);
  if (rec === null) fail(`${label} 须为 { min, max } 对象，实际 ${show(v)}`);
  const min = asVec3(rec.min);
  if (min === null) fail(`${label}.min 须为 3 个有限数数组，实际 ${show(rec.min)}`);
  const max = asVec3(rec.max);
  if (max === null) fail(`${label}.max 须为 3 个有限数数组，实际 ${show(rec.max)}`);
  for (let axis = 0; axis < 3; axis++) {
    if (min[axis] > max[axis]) {
      fail(`${label} 第 ${axis} 轴 min=${min[axis]} > max=${max[axis]}`);
    }
  }
  return { min: [min[0], min[1], min[2]], max: [max[0], max[1], max[2]] };
}

/**
 * 解析并校验 manifest（输入 JSON 字符串或已 parse 的对象），返回归一化 {@link SplatManifest}。
 * 拒绝：非对象根、未知 format/version、缺字段、枚举值非法、非有限数、count 非正整数、
 * id 重复/为空、url 重复/为空、bbox min > max、tiles 超上限、totalCount 与 Σcount 不一致、generator 非对象。
 * 容忍未知额外字段（归一化输出时丢弃）。错误信息统一以 `SplatManifest: ` 开头。
 */
export function parseSplatManifest(input: string | unknown): SplatManifest {
  let root: unknown = input;
  if (typeof input === 'string') {
    try {
      root = JSON.parse(input);
    } catch (e) {
      fail(`JSON 解析失败：${e instanceof Error ? e.message : String(e)}`);
    }
  }
  const rec = asRecord(root);
  if (rec === null) fail(`manifest 根须为 JSON 对象，实际 ${show(root)}`);
  if (rec.format !== SPLAT_MANIFEST_FORMAT) {
    fail(`format 未知（${show(rec.format)}），期望 "${SPLAT_MANIFEST_FORMAT}"`);
  }
  if (rec.version !== SPLAT_MANIFEST_VERSION) {
    fail(`version 未知（${show(rec.version)}），期望 ${SPLAT_MANIFEST_VERSION}`);
  }

  const src = asRecord(rec.source);
  if (src === null) fail(`source 须为对象，实际 ${show(rec.source)}`);
  const sformat = src.format;
  if (sformat !== 'ply' && sformat !== 'spz') {
    fail(`source.format 须为 'ply' 或 'spz'，实际 ${show(sformat)}`);
  }
  const cs = src.coordinateSystem;
  if (cs !== null && cs !== 'RUB' && cs !== 'RDF') {
    fail(`source.coordinateSystem 须为 null / 'RUB' / 'RDF'，实际 ${show(cs)}`);
  }
  const deg = src.shDegree;
  if (typeof deg !== 'number' || !Number.isInteger(deg) || deg < 0 || deg > 4) {
    fail(`source.shDegree 须为 0..4 的整数，实际 ${show(deg)}`);
  }

  const boundsRec = asRecord(rec.bounds);
  if (boundsRec === null) fail(`bounds 须为对象，实际 ${show(rec.bounds)}`);
  const bc = asVec3(boundsRec.center);
  if (bc === null) fail(`bounds.center 须为 3 个有限数数组，实际 ${show(boundsRec.center)}`);
  const br = asFinite(boundsRec.radius);
  if (br === null || br < 0) fail(`bounds.radius 须为有限非负数，实际 ${show(boundsRec.radius)}`);

  const tilesRaw = rec.tiles;
  if (!Array.isArray(tilesRaw)) fail(`tiles 须为数组，实际 ${show(tilesRaw)}`);
  if (tilesRaw.length > SPLAT_MANIFEST_MAX_TILES) {
    fail(`tiles 数量 ${tilesRaw.length} 超上限 ${SPLAT_MANIFEST_MAX_TILES}`);
  }

  const ids = new Set<string>();
  const urls = new Set<string>();
  const tiles: SplatManifestTile[] = new Array<SplatManifestTile>(tilesRaw.length);
  let sumCount = 0;
  for (let i = 0; i < tilesRaw.length; i++) {
    const t = asRecord(tilesRaw[i]);
    if (t === null) fail(`tiles[${i}] 须为对象，实际 ${show(tilesRaw[i])}`);
    const id = asNonEmptyString(t.id);
    if (id === null) fail(`tiles[${i}].id 须为非空字符串，实际 ${show(t.id)}`);
    if (ids.has(id)) fail(`tiles[${i}].id 重复（${id}）`);
    ids.add(id);
    const url = asNonEmptyString(t.url);
    if (url === null) fail(`tiles[${i}].url 须为非空字符串，实际 ${show(t.url)}`);
    if (urls.has(url)) fail(`tiles[${i}].url 重复（${url}）`);
    urls.add(url);
    const count = asPositiveCount(t.count);
    if (count === null) fail(`tiles[${i}].count 须为正安全整数，实际 ${show(t.count)}`);
    const center = asVec3(t.center);
    if (center === null) fail(`tiles[${i}].center 须为 3 个有限数数组，实际 ${show(t.center)}`);
    const radius = asFinite(t.radius);
    if (radius === null || radius < 0) fail(`tiles[${i}].radius 须为有限非负数，实际 ${show(t.radius)}`);
    const bbox = t.bbox !== undefined ? parseBbox(t.bbox, `tiles[${i}].bbox`) : undefined;
    const level = t.level !== undefined ? asUint(t.level, `tiles[${i}].level`) : 0;
    const morton = t.morton !== undefined ? asUint(t.morton, `tiles[${i}].morton`) : undefined;
    sumCount += count;
    if (!Number.isSafeInteger(sumCount)) fail('tiles 的 count 总和超出安全整数范围');
    const tile: SplatManifestTile = { id, url, count, center, radius, level };
    if (bbox !== undefined) tile.bbox = bbox;
    if (morton !== undefined) tile.morton = morton;
    tiles[i] = tile;
  }

  let totalCount: number | undefined;
  if (rec.totalCount !== undefined) {
    const n = asUint(rec.totalCount, 'totalCount');
    if (n !== sumCount) fail(`totalCount (${n}) 与 Σtiles.count (${sumCount}) 不一致`);
    totalCount = n;
  }

  let generator: Record<string, unknown> | undefined;
  if (rec.generator !== undefined) {
    const g = asRecord(rec.generator);
    if (g === null) fail(`generator 须为对象，实际 ${show(rec.generator)}`);
    generator = g;
  }

  const manifest: SplatManifest = {
    format: SPLAT_MANIFEST_FORMAT,
    version: SPLAT_MANIFEST_VERSION,
    source: {
      format: sformat,
      coordinateSystem: cs as 'RUB' | 'RDF' | null,
      shDegree: deg as SplatShDegree,
    },
    bounds: { center: bc, radius: br },
    tiles,
  };
  if (totalCount !== undefined) manifest.totalCount = totalCount;
  if (generator !== undefined) manifest.generator = generator;
  return manifest;
}

// 根相对 manifest URL 解析用的哑基（让标准 URL 解析器处理 './'、'../' 与查询参数后剥掉 origin）。
const DUMMY_BASE = 'http://local.invalid/';
// 纯相对 manifestUrl 且无 baseUrl / document.baseURI 可用时（典型：Node 单测）的兜底基。
const FALLBACK_BASE = 'http://localhost/';

/**
 * 把块 URL 解析到 manifest URL 之下：
 *  - ① chunkUrl 自身是绝对 URL → 原样返回（规范化后）；
 *  - ② manifestUrl 是绝对 URL → `new URL(chunkUrl, manifestUrl)`；
 *  - ③ manifestUrl 是根相对（`/` 开头）→ 哑基规范化后剥 origin，返回 `/` 开头路径（保留 search/hash）；
 *  - ④ manifestUrl 是纯相对（如 `tiles/m.json`）→ 先按文档基解析出完整基（baseUrl 参数优先，
 *    其次 `document.baseURI`，最后兜底 `http://localhost/`），返回完整 URL。
 * 纯相对分支返回完整 URL 而非剥 origin 的路径：相对 manifest 解析出的相对 chunk 必须带上页面
 * 目录前缀（页面 `/app/index.html` + `tiles/m.json` → `.../app/tiles/tile-0.ply`），剥 origin 会
 * 丢前缀导致 404；浏览器下 `document.baseURI` 给出绝对 URL，Node 无 document 时兜底 `http://localhost/...`。
 * 任一步全部失败抛 `SplatManifest: 无法解析块 URL ...`。
 */
export function resolveChunkUrl(manifestUrl: string, chunkUrl: string, baseUrl?: string): string {
  if (typeof chunkUrl !== 'string' || chunkUrl.length === 0) {
    fail(`块 URL 须为非空字符串，实际 ${show(chunkUrl)}`);
  }
  // ① chunkUrl 自身绝对？失败说明是相对路径 → 进入 ②。
  try {
    return new URL(chunkUrl).toString();
  } catch {
    // 非绝对 URL：按相对路径继续解析（最终失败会在 ④ 之后报错并带上两者）。
  }
  if (typeof manifestUrl !== 'string' || manifestUrl.length === 0) {
    fail(`无法解析块 URL "${chunkUrl}"：manifest URL 须为非空字符串，实际 ${show(manifestUrl)}`);
  }
  // ② manifestUrl 是绝对 URL → 标准相对解析。
  try {
    return new URL(chunkUrl, manifestUrl).toString();
  } catch {
    // manifestUrl 无协议（根相对或纯相对）→ 进入 ③ / ④。
  }
  if (manifestUrl.startsWith('/')) {
    // ③ 根相对 manifest URL：先让标准解析器把 manifestUrl 规范化到哑基 origin 下，再相对解析
    // chunkUrl，剥掉 origin 得到 `/` 开头的根相对路径（保留 search / hash）。
    try {
      const base = new URL(manifestUrl, DUMMY_BASE);
      const resolved = new URL(chunkUrl, base);
      return resolved.pathname + resolved.search + resolved.hash;
    } catch (e) {
      fail(
        `无法解析块 URL "${chunkUrl}" 相对 manifest URL "${manifestUrl}"：${e instanceof Error ? e.message : String(e)}`,
      );
    }
  }
  // ④ 纯相对 manifest URL：相对文档基解析（baseUrl → document.baseURI → http://localhost/），
  // 返回完整 URL 以保住页面目录前缀。
  try {
    if (baseUrl !== undefined && (typeof baseUrl !== 'string' || baseUrl.length === 0)) {
      fail(`baseUrl 须为非空字符串，实际 ${show(baseUrl)}`);
    }
    let docBase: string;
    if (baseUrl !== undefined) {
      docBase = baseUrl;
    } else if (typeof document !== 'undefined' && typeof document.baseURI === 'string' && document.baseURI.length > 0) {
      docBase = document.baseURI;
    } else {
      docBase = FALLBACK_BASE;
    }
    const base = new URL(manifestUrl, docBase);
    return new URL(chunkUrl, base).toString();
  } catch (e) {
    if (e instanceof Error && e.message.startsWith('SplatManifest: ')) throw e;
    fail(
      `无法解析块 URL "${chunkUrl}" 相对 manifest URL "${manifestUrl}"：${e instanceof Error ? e.message : String(e)}`,
    );
  }
}

/**
 * 序列化 manifest 为 JSON 字符串（先走 {@link parseSplatManifest} 同一校验器归一化，键序固定：
 * format / version / source / bounds / tiles[? bbox][level][? morton] / totalCount / generator）。
 * 缺省 2 空格缩进；`options.pretty` 可设 false（紧凑）或数字（0..10 空格）。
 */
export function serializeSplatManifest(
  manifest: SplatManifest | unknown,
  options: SplatManifestSerializeOptions = {},
): string {
  const m = parseSplatManifest(manifest);
  const ordered: Record<string, unknown> = {
    format: m.format,
    version: m.version,
    source: {
      format: m.source.format,
      coordinateSystem: m.source.coordinateSystem,
      shDegree: m.source.shDegree,
    },
    bounds: {
      center: [m.bounds.center[0], m.bounds.center[1], m.bounds.center[2]],
      radius: m.bounds.radius,
    },
    tiles: m.tiles.map((t) => {
      const out: Record<string, unknown> = {
        id: t.id,
        url: t.url,
        count: t.count,
        center: [t.center[0], t.center[1], t.center[2]],
        radius: t.radius,
      };
      if (t.bbox !== undefined) {
        out.bbox = { min: [t.bbox.min[0], t.bbox.min[1], t.bbox.min[2]], max: [t.bbox.max[0], t.bbox.max[1], t.bbox.max[2]] };
      }
      out.level = t.level;
      if (t.morton !== undefined) out.morton = t.morton;
      return out;
    }),
  };
  if (m.totalCount !== undefined) ordered.totalCount = m.totalCount;
  if (m.generator !== undefined) ordered.generator = m.generator;

  let indent: number;
  const pretty = options.pretty;
  if (pretty === undefined || pretty === true) {
    indent = 2;
  } else if (pretty === false) {
    indent = 0;
  } else if (typeof pretty === 'number' && Number.isFinite(pretty)) {
    indent = Math.max(0, Math.min(10, Math.floor(pretty)));
  } else {
    fail(`pretty 须为布尔或有限数，实际 ${show(pretty)}`);
  }
  return indent === 0 ? JSON.stringify(ordered) : JSON.stringify(ordered, null, indent);
}
