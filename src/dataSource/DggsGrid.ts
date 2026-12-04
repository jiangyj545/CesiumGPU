/**
 * DggsGrid - 零外部依赖的全球离散格网（DGGS）引擎。
 *
 * 支持四大主流离散空间索引与高性能海量点聚合：
 * 1. Geohash（Base32 经纬交替二分 + 8 邻域 + 矩形多边形）
 * 2. OLC（Open Location Code / Plus Codes 标准 20 字符集编解码）
 * 3. HexGrid（H3 兼容投影六边形多级剖分：轴坐标 cube-rounding + 6 顶点环 + 6 邻域）
 * 4. S2QuadGrid（S2 风格 6 面立方体球面投影四叉树格网 + 4 角点球面多边形）
 */

export type DggsSystem = 'geohash' | 'olc' | 'hex' | 's2';

export interface GeoBBox {
  west: number;
  south: number;
  east: number;
  north: number;
}

export interface GeohashDecoded {
  lon: number;
  lat: number;
  bbox: GeoBBox;
}

export interface OlcDecoded {
  lon: number;
  lat: number;
  bbox: GeoBBox;
}

export interface S2CellInfo {
  face: number;
  level: number;
  i: number;
  j: number;
  token: string;
}

export interface DggsAggregatePoint {
  lon: number;
  lat: number;
  value?: number;
}

export interface DggsAggregateCell {
  cellId: string;
  count: number;
  sum: number;
  mean: number;
  max: number;
  polygon: Array<[number, number]>;
}

export const GEOHASH_BASE32 = '0123456789bcdefghjkmnpqrstuvwxyz';
export const OLC_ALPHABET = '23456789CFGHJMPQRVWX';

const GEOHASH_REV: Record<string, number> = {};
for (let i = 0; i < GEOHASH_BASE32.length; i++) GEOHASH_REV[GEOHASH_BASE32[i]] = i;

const OLC_REV: Record<string, number> = {};
for (let i = 0; i < OLC_ALPHABET.length; i++) OLC_REV[OLC_ALPHABET[i]] = i;

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const MAX_MERC_LAT = 85.05112878;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function normLon(lon: number): number {
  let x = ((lon + 180) % 360 + 360) % 360 - 180;
  if (x === -180 && lon > 0) x = 180;
  return x;
}

// ────────────────────────── 1. Geohash ──────────────────────────

export function encodeGeohash(lon: number, lat: number, precision: number = 6): string {
  const prec = Math.max(1, Math.min(12, Math.floor(precision)));
  const lo = normLon(lon);
  const la = clamp(lat, -90, 90);
  let minLon = -180, maxLon = 180;
  let minLat = -90, maxLat = 90;
  let isEven = true;
  let bit = 0;
  let ch = 0;
  let out = '';

  while (out.length < prec) {
    if (isEven) {
      const mid = (minLon + maxLon) * 0.5;
      if (lo >= mid) {
        ch = (ch << 1) | 1;
        minLon = mid;
      } else {
        ch <<= 1;
        maxLon = mid;
      }
    } else {
      const mid = (minLat + maxLat) * 0.5;
      if (la >= mid) {
        ch = (ch << 1) | 1;
        minLat = mid;
      } else {
        ch <<= 1;
        maxLat = mid;
      }
    }
    isEven = !isEven;
    bit++;
    if (bit === 5) {
      out += GEOHASH_BASE32[ch];
      bit = 0;
      ch = 0;
    }
  }
  return out;
}

export function decodeGeohash(hash: string): GeohashDecoded {
  const s = hash.trim().toLowerCase();
  if (!s) throw new Error('decodeGeohash: hash must not be empty');
  let minLon = -180, maxLon = 180;
  let minLat = -90, maxLat = 90;
  let isEven = true;

  for (let i = 0; i < s.length; i++) {
    const cd = GEOHASH_REV[s[i]];
    if (cd === undefined) {
      throw new Error(`decodeGeohash: invalid base32 character "${s[i]}"`);
    }
    for (let mask = 16; mask >= 1; mask >>= 1) {
      if (isEven) {
        const mid = (minLon + maxLon) * 0.5;
        if (cd & mask) minLon = mid;
        else maxLon = mid;
      } else {
        const mid = (minLat + maxLat) * 0.5;
        if (cd & mask) minLat = mid;
        else maxLat = mid;
      }
      isEven = !isEven;
    }
  }
  return {
    lon: (minLon + maxLon) * 0.5,
    lat: (minLat + maxLat) * 0.5,
    bbox: { west: minLon, south: minLat, east: maxLon, north: maxLat },
  };
}

export function geohashPolygon(hash: string): Array<[number, number]> {
  const { west, south, east, north } = decodeGeohash(hash).bbox;
  return [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
    [west, south],
  ];
}

export function geohashNeighbors(hash: string): string[] {
  const dec = decodeGeohash(hash);
  const dLon = dec.bbox.east - dec.bbox.west;
  const dLat = dec.bbox.north - dec.bbox.south;
  const dirs: Array<[number, number]> = [
    [-1, 1], [0, 1], [1, 1],
    [-1, 0],         [1, 0],
    [-1, -1], [0, -1], [1, -1],
  ];
  return dirs.map(([dx, dy]) =>
    encodeGeohash(dec.lon + dx * dLon, clamp(dec.lat + dy * dLat, -89.999, 89.999), hash.length),
  );
}

// ────────────────────────── 2. OLC (Plus Codes) ──────────────────────────

export function encodeOlc(lon: number, lat: number, codeLength: number = 10): string {
  const len = Math.floor(codeLength);
  if (len < 2 || len > 10 || len % 2 !== 0) {
    throw new Error(`encodeOlc: codeLength must be an even integer in [2, 10], got ${codeLength}`);
  }
  let latVal = clamp(lat, -90, 90) + 90;
  if (latVal >= 180) latVal = 180 - 1e-9;
  let lonVal = normLon(lon) + 180;
  if (lonVal >= 360) lonVal = 360 - 1e-9;

  const pairs = len / 2;
  let res = 20;
  let code = '';
  for (let p = 0; p < pairs; p++) {
    const latDigit = Math.min(19, Math.floor(latVal / res));
    const lonDigit = Math.min(19, Math.floor(lonVal / res));
    latVal -= latDigit * res;
    lonVal -= lonDigit * res;
    code += OLC_ALPHABET[latDigit] + OLC_ALPHABET[lonDigit];
    if (p === 3 && pairs > 4) code += '+';
    res /= 20;
  }
  if (pairs <= 4) {
    code = code.padEnd(8, '0') + '+';
  }
  return code;
}

export function decodeOlc(code: string): OlcDecoded {
  const clean = code.trim().toUpperCase().replace(/\+/g, '').replace(/0+$/g, '');
  if (clean.length < 2 || clean.length % 2 !== 0) {
    throw new Error(`decodeOlc: invalid OLC code "${code}"`);
  }
  let latLo = -90;
  let lonLo = -180;
  let res = 20;
  for (let i = 0; i < clean.length; i += 2) {
    const latD = OLC_REV[clean[i]];
    const lonD = OLC_REV[clean[i + 1]];
    if (latD === undefined || lonD === undefined) {
      throw new Error(`decodeOlc: invalid character in "${code}"`);
    }
    latLo += latD * res;
    lonLo += lonD * res;
    res /= 20;
  }
  const cellSpan = res * 20;
  return {
    lon: lonLo + cellSpan * 0.5,
    lat: latLo + cellSpan * 0.5,
    bbox: {
      west: lonLo,
      south: latLo,
      east: lonLo + cellSpan,
      north: latLo + cellSpan,
    },
  };
}

export function olcPolygon(code: string): Array<[number, number]> {
  const { west, south, east, north } = decodeOlc(code).bbox;
  return [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
    [west, south],
  ];
}

// ────────────────────────── 3. HexGrid（H3 兼容投影六边形多级格网） ──────────────────────────

const SQRT3 = Math.sqrt(3);
const MERC_HALF_WORLD = Math.PI * 6378137.0;

function lonLatToMerc(lon: number, lat: number): [number, number] {
  const clat = clamp(lat, -MAX_MERC_LAT, MAX_MERC_LAT);
  const x = (normLon(lon) / 180) * MERC_HALF_WORLD;
  const y = Math.log(Math.tan(Math.PI * 0.25 + clat * DEG2RAD * 0.5)) * 6378137.0;
  return [x, y];
}

function mercToLonLat(x: number, y: number): [number, number] {
  const lon = (x / MERC_HALF_WORLD) * 180;
  const lat = (2 * Math.atan(Math.exp(y / 6378137.0)) - Math.PI * 0.5) * RAD2DEG;
  return [normLon(lon), clamp(lat, -MAX_MERC_LAT, MAX_MERC_LAT)];
}

/** 分辨率 r (0..12) 对应六边形外接圆半径（米）。 */
export function hexRadiusMeters(resolution: number): number {
  const r = Math.max(0, Math.min(12, Math.floor(resolution)));
  return 1_200_000 / Math.pow(2.5, r);
}

function axialRound(qf: number, rf: number): [number, number] {
  const sf = -qf - rf;
  let q = Math.round(qf);
  let r = Math.round(rf);
  const s = Math.round(sf);
  const dq = Math.abs(q - qf);
  const dr = Math.abs(r - rf);
  const ds = Math.abs(s - sf);
  if (dq > dr && dq > ds) q = -r - s;
  else if (dr > ds) r = -q - s;
  return [q, r];
}

export function lonLatToHexCell(lon: number, lat: number, resolution: number = 6): string {
  const res = Math.max(0, Math.min(12, Math.floor(resolution)));
  const size = hexRadiusMeters(res);
  const [x, y] = lonLatToMerc(lon, lat);
  // Pointy-top 六边形轴坐标公式
  const qf = ((SQRT3 / 3) * x - (1 / 3) * y) / size;
  const rf = ((2 / 3) * y) / size;
  const [q, r] = axialRound(qf, rf);
  return `h${res}:${q}:${r}`;
}

function parseHexCell(cellId: string): { res: number; q: number; r: number } {
  const m = /^h(\d+):(-?\d+):(-?\d+)$/.exec(cellId);
  if (!m) throw new Error(`HexGrid: invalid cellId "${cellId}"`);
  return { res: Number(m[1]), q: Number(m[2]), r: Number(m[3]) };
}

export function hexCellToPolygon(cellId: string): Array<[number, number]> {
  const { res, q, r } = parseHexCell(cellId);
  const size = hexRadiusMeters(res);
  const cx = size * (SQRT3 * q + (SQRT3 * 0.5) * r);
  const cy = size * (1.5 * r);
  const ring: Array<[number, number]> = [];
  for (let i = 0; i < 6; i++) {
    const angle = (60 * i - 30) * DEG2RAD;
    ring.push(mercToLonLat(cx + size * Math.cos(angle), cy + size * Math.sin(angle)));
  }
  ring.push([ring[0][0], ring[0][1]]);
  return ring;
}

export function hexNeighbors(cellId: string): string[] {
  const { res, q, r } = parseHexCell(cellId);
  const deltas: Array<[number, number]> = [
    [1, 0], [1, -1], [0, -1],
    [-1, 0], [-1, 1], [0, 1],
  ];
  return deltas.map(([dq, dr]) => `h${res}:${q + dq}:${r + dr}`);
}

// ────────────────────────── 4. S2 风格 6 面立方体球面格网 ──────────────────────────

function lonLatToUnitSphere(lon: number, lat: number): [number, number, number] {
  const lo = normLon(lon) * DEG2RAD;
  const la = clamp(lat, -90, 90) * DEG2RAD;
  const cl = Math.cos(la);
  return [cl * Math.cos(lo), cl * Math.sin(lo), Math.sin(la)];
}

function faceUvToSphere(face: number, u: number, v: number): [number, number, number] {
  let x = 0, y = 0, z = 0;
  switch (face) {
    case 0: x = 1; y = u; z = v; break;
    case 1: x = -u; y = 1; z = v; break;
    case 2: x = -u; y = -v; z = 1; break;
    case 3: x = -1; y = -v; z = -u; break;
    case 4: x = v; y = -1; z = -u; break;
    default: x = v; y = u; z = -1; break;
  }
  const mag = Math.hypot(x, y, z) || 1;
  return [x / mag, y / mag, z / mag];
}

function sphereToFaceUv(x: number, y: number, z: number): { face: number; u: number; v: number } {
  const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
  let face = 0;
  if (ax >= ay && ax >= az) face = x >= 0 ? 0 : 3;
  else if (ay >= ax && ay >= az) face = y >= 0 ? 1 : 4;
  else face = z >= 0 ? 2 : 5;

  switch (face) {
    case 0: return { face, u: y / x, v: z / x };
    case 1: return { face, u: -x / y, v: z / y };
    case 2: return { face, u: -x / z, v: -y / z };
    case 3: return { face, u: z / x, v: y / x };
    case 4: return { face, u: z / y, v: -x / y };
    default: return { face, u: -y / z, v: -x / z };
  }
}

export function lonLatToS2Cell(lon: number, lat: number, level: number = 8): S2CellInfo {
  const lv = Math.max(0, Math.min(18, Math.floor(level)));
  const [x, y, z] = lonLatToUnitSphere(lon, lat);
  const { face, u, v } = sphereToFaceUv(x, y, z);
  const n = 1 << lv;
  const s = clamp((u + 1) * 0.5, 0, 1 - 1e-12);
  const t = clamp((v + 1) * 0.5, 0, 1 - 1e-12);
  const i = Math.min(n - 1, Math.floor(s * n));
  const j = Math.min(n - 1, Math.floor(t * n));
  return { face, level: lv, i, j, token: `s2:${face}:${lv}:${i}:${j}` };
}

export function s2CellToPolygon(token: string): Array<[number, number]> {
  const m = /^s2:([0-5]):(\d+):(\d+):(\d+)$/.exec(token);
  if (!m) throw new Error(`S2QuadGrid: invalid token "${token}"`);
  const face = Number(m[1]);
  const level = Number(m[2]);
  const i = Number(m[3]);
  const j = Number(m[4]);
  const n = 1 << level;

  const corners: Array<[number, number]> = [
    [i / n, j / n],
    [(i + 1) / n, j / n],
    [(i + 1) / n, (j + 1) / n],
    [i / n, (j + 1) / n],
  ];
  const ring: Array<[number, number]> = corners.map(([s, t]) => {
    const [x, y, z] = faceUvToSphere(face, s * 2 - 1, t * 2 - 1);
    const lon = Math.atan2(y, x) * RAD2DEG;
    const lat = Math.asin(clamp(z, -1, 1)) * RAD2DEG;
    return [lon, lat];
  });
  ring.push([ring[0][0], ring[0][1]]);
  return ring;
}

// ────────────────────────── 5. 海量点 DGGS 聚合器 ──────────────────────────

export function aggregatePointsToDggs(
  points: readonly DggsAggregatePoint[],
  system: DggsSystem,
  resolution: number,
): DggsAggregateCell[] {
  const buckets = new Map<string, { count: number; sum: number; max: number }>();

  for (let idx = 0; idx < points.length; idx++) {
    const pt = points[idx];
    if (!Number.isFinite(pt.lon) || !Number.isFinite(pt.lat)) continue;
    let id: string;
    if (system === 'geohash') id = encodeGeohash(pt.lon, pt.lat, resolution);
    else if (system === 'olc') id = encodeOlc(pt.lon, pt.lat, Math.max(2, Math.min(10, Math.floor(resolution / 2) * 2)));
    else if (system === 'hex') id = lonLatToHexCell(pt.lon, pt.lat, resolution);
    else id = lonLatToS2Cell(pt.lon, pt.lat, resolution).token;

    const v = Number.isFinite(pt.value) ? pt.value! : 1;
    const acc = buckets.get(id);
    if (!acc) {
      buckets.set(id, { count: 1, sum: v, max: v });
    } else {
      acc.count++;
      acc.sum += v;
      if (v > acc.max) acc.max = v;
    }
  }

  const out: DggsAggregateCell[] = [];
  for (const [cellId, acc] of buckets.entries()) {
    let polygon: Array<[number, number]>;
    if (system === 'geohash') polygon = geohashPolygon(cellId);
    else if (system === 'olc') polygon = olcPolygon(cellId);
    else if (system === 'hex') polygon = hexCellToPolygon(cellId);
    else polygon = s2CellToPolygon(cellId);

    out.push({
      cellId,
      count: acc.count,
      sum: acc.sum,
      mean: acc.sum / acc.count,
      max: acc.max,
      polygon,
    });
  }
  return out;
}
