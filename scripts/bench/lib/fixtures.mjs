// fixtures.mjs – bench 夹具生成与校验（纯 Node ESM，零外部依赖）。
//
// 夹具落 `<runDir>/fixtures/<name>/`（.omc/tmp 下，不入库），每个目录带 `manifest.json`：
// `{ schemaVersion: 1, name, params, files: { relPath: { bytes, sha256 } } }`。
// 校验规则：params 全等 + 文件列表全等 + 每个文件字节数/哈希一致 → 复用；否则重建。
// 生成全程确定（固定种子、无时间戳），同参数两次生成 sha 一致。
//
// 夹具清单（与 .omc/plans/perf-bench-design.md §2/§6 对应）：
//   city-b3dm/   scripts/buildSampleCityTileset.mjs --out … --scale 2（规范 28B 头 b3dm，160 瓦片）
//   city-gltf/   scripts/buildSampleCityTileset.mjs --out … --scale 2 --gltf-content（3D Tiles 1.1 glb 直链）
//   points-1m/   4 × 262,144 规范 pnts（28B 头，POSITION f32×3 + RGBA u8×4）+ tileset.json
//   splats-1m/   splats-1m.ply（binary_little_endian，1,048,576 高斯，阶 0 直流色）

import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import {
  existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync,
} from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  encodeSplatPly, makeSyntheticSplats, mulberry32, summarizeSplatRaw,
} from './synth-splats.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, '..', '..', '..');
const CITY_SCRIPT = join(REPO_ROOT, 'scripts', 'buildSampleCityTileset.mjs');

/** 夹具名 → 相对 `<runDir>/fixtures/` 的子目录名。 */
export const FIXTURE_NAMES = ['city-b3dm', 'city-gltf', 'points-1m', 'splats-1m'];
/** 场景默认规模（与设计稿一致）。 */
export const DEFAULTS = Object.freeze({
  cityScale: 2,
  pointTiles: 4,
  pointsPerTile: 262_144,
  splatCount: 1_048_576,
  seed: 20261218,
});

const pad8 = (n) => (8 - (n % 8)) % 8;
const slash = (p) => p.replace(/\\/g, '/');

/** SHA-256（hex）——Buffer / TypedArray / ArrayBuffer 均可。 */
export function sha256Bytes(bytes) {
  const h = createHash('sha256');
  if (ArrayBuffer.isView(bytes)) h.update(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
  else if (bytes instanceof ArrayBuffer) h.update(new Uint8Array(bytes));
  else h.update(bytes);
  return h.digest('hex');
}

// ── pnts（纯函数，供单测与 points-1m 夹具共用）──────────────────────────────

/**
 * 规范 pnts 容器（3D Tiles 1.0）：28 B 头（7×uint32，magic 'pnts'，version 1）
 * + featureTable JSON（空格 0x20 补齐到 8 字节边界）+ 二进表（0 补齐到 8 字节）。
 * 二进表布局：positions f32 LE ×3（0 起）+ RGBA u8 ×4（紧接在位置之后）。
 * @param {{ positions: Float32Array | number[], colors: Uint8Array | number[], featureTableJson?: object }} input
 * @returns {{ buffer: ArrayBuffer, featureTableJson: object, byteLength: number, pointsLength: number }}
 */
export function buildPntsBuffer(input) {
  const { positions, colors } = input;
  if (positions.length % 3 !== 0) throw new Error('buildPntsBuffer: positions 长度必须是 3 的倍数');
  const pointsLength = positions.length / 3;
  if (colors.length !== pointsLength * 4) {
    throw new Error(`buildPntsBuffer: RGBA 长度 ${colors.length} ≠ pointsLength×4 ${pointsLength * 4}`);
  }
  if (!Number.isInteger(pointsLength) || pointsLength <= 0) {
    throw new Error('buildPntsBuffer: POINTS_LENGTH 必须为正整数');
  }
  const featureTableJson = input.featureTableJson ?? {
    POINTS_LENGTH: pointsLength,
    POSITION: { byteOffset: 0 },
    RGBA: { byteOffset: pointsLength * 12 },
  };
  const posBytes = new Uint8Array(positions.buffer, positions.byteOffset, positions.byteLength);
  const rawJson = new TextEncoder().encode(JSON.stringify(featureTableJson));
  const jsonLen = rawJson.length + pad8(28 + rawJson.length);
  const binLen = pointsLength * 16;
  const total = 28 + jsonLen + binLen;
  const out = new ArrayBuffer(total);
  const dv = new DataView(out);
  const u8 = new Uint8Array(out);
  dv.setUint32(0, 0x73746e70, true); // 'pnts'
  dv.setUint32(4, 1, true);
  dv.setUint32(8, total, true);
  dv.setUint32(12, jsonLen, true);
  dv.setUint32(16, binLen, true);
  dv.setUint32(20, 0, true);
  dv.setUint32(24, 0, true);
  if (posBytes.byteLength !== pointsLength * 12) {
    // 非连续或带偏移的视图：逐元素复制，保持字节精确
    const f32 = new Float32Array(out, 28 + jsonLen, pointsLength * 3);
    for (let i = 0; i < positions.length; i++) f32[i] = positions[i];
  } else {
    u8.set(posBytes, 28 + jsonLen);
  }
  u8.set(colors instanceof Uint8Array ? colors : new Uint8Array(colors), 28 + jsonLen + pointsLength * 12);
  u8.fill(0x20, 28 + rawJson.length, 28 + jsonLen);
  u8.set(rawJson, 28);
  return { buffer: out, featureTableJson, byteLength: total, pointsLength };
}

/**
 * 生成第 `tileIndex` 个象限瓦片的点（根 ENU 局部米制坐标：x 东、y 北、z 上）。
 * 4 瓦片按 x<0/≥0（东/西）、y<0/≥0（南/北）分 2×2 象限，覆盖 100 m × 100 m × 20 m。
 * @returns {{ positions: Float32Array, colors: Uint8Array }}
 */
export function makePointsQuadrant({ count, seed, tileIndex }) {
  if (!Number.isInteger(count) || count <= 0) throw new Error('makePointsQuadrant: count 必须为正整数');
  if (tileIndex < 0 || tileIndex > 3) throw new Error('makePointsQuadrant: tileIndex ∈ [0,3]');
  const rng = mulberry32((seed + tileIndex * 7919) >>> 0);
  const positions = new Float32Array(count * 3);
  const colors = new Uint8Array(count * 4);
  const xi = tileIndex & 1;
  const yi = (tileIndex >> 1) & 1;
  for (let i = 0; i < count; i++) {
    // 象限内均匀随机（2×2 象限拼成 100 m × 100 m 全幅）
    const x = -50 + ((xi + rng()) / 2) * 100;
    const y = -50 + ((yi + rng()) / 2) * 100;
    const h = 2 + 10 * (0.5 + 0.5 * Math.sin(x / 8) * Math.cos(y / 8)) + rng() * 2;
    const z = Math.min(20, Math.max(0, h));
    const o = i * 3;
    positions[o] = x;
    positions[o + 1] = y;
    positions[o + 2] = z;
    const t = z / 20;
    // 色带随高度：亮度（0.299r+0.587g+0.114b）必须随 z 强变化——bench 探针方差判据是亮度方差，
    // v1 配色（r 升 / g,b 降）亮度几乎恒定（138.8→136.2）导致方差 0.09 假阴性。
    colors[i * 4] = Math.round(20 + 235 * t);           // r：0.08→1.0
    colors[i * 4 + 1] = Math.round(60 + 170 * t);       // g：0.24→0.9
    colors[i * 4 + 2] = Math.round(220 - 60 * t);       // b：0.86→0.63
    colors[i * 4 + 3] = 255;
  }
  return { positions, colors };
}

// ── ENU → ECEF（与 buildSampleCityTileset.mjs 同式，米制列主序）──────────────

/** points-1m 站点（光谷，与 sample-city 同位置，避免两夹具地球坐标不一致）。 */
export const POINTS_SITE = Object.freeze({ lon: 114.4057, lat: 30.507 });

const WGS84_A = 6378137.0;
const WGS84_B = 6356752.3142;
const WGS84_E2 = 1.0 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A);

function geodeticToEcef(lonRad, latRad, heightM) {
  const sinLat = Math.sin(latRad), cosLat = Math.cos(latRad);
  const cosLon = Math.cos(lonRad), sinLon = Math.sin(lonRad);
  const N = WGS84_A / Math.sqrt(1.0 - WGS84_E2 * sinLat * sinLat);
  return {
    x: (N + heightM) * cosLat * cosLon,
    y: (N + heightM) * cosLat * sinLon,
    z: (N * (1.0 - WGS84_E2) + heightM) * sinLat,
  };
}

/** ENU → 米制 ECEF 4×4（列主序，tileset.json transform 格式）。 */
export function enuToEcefMatrix(lonDeg, latDeg, heightM = 0) {
  const p = geodeticToEcef(lonDeg * Math.PI / 180, latDeg * Math.PI / 180, heightM);
  const lon = Math.atan2(p.y, p.x);
  const latG = Math.atan2(p.z, Math.hypot(p.x, p.y));
  const sinLon = Math.sin(lon), cosLon = Math.cos(lon);
  const sinLat = Math.sin(latG), cosLat = Math.cos(latG);
  return [
    -sinLon, cosLon, 0, 0,
    -sinLat * cosLon, -sinLat * sinLon, cosLat, 0,
    cosLat * cosLon, cosLat * sinLon, sinLat, 0,
    p.x, p.y, p.z, 1,
  ];
}

/**
 * points-1m tileset.json（纯函数，供单测与 ensurePointsFixture 共用）。
 * 4 象限子瓦片（geometricError 0，叶子）+ 根（ENU transform，REPLACE）。
 * 点在根局部 ENU 米制系：x 东、y 北、z 上，范围 [-50,50]×[-50,50]×[0,20]。
 */
export function buildPointsTileset(lonDeg, latDeg) {
  const children = [];
  for (let k = 0; k < 4; k++) {
    const xi = k & 1;
    const yi = (k >> 1) & 1;
    children.push({
      boundingVolume: {
        box: [xi === 0 ? -25 : 25, yi === 0 ? -25 : 25, 10, 26, 0, 0, 0, 26, 0, 0, 0, 11],
      },
      geometricError: 0,
      content: { uri: `tiles/pnts_${k}.pnts` },
    });
  }
  return {
    asset: { version: '1.1' },
    geometricError: 20000,
    root: {
      transform: enuToEcefMatrix(lonDeg, latDeg, 0),
      boundingVolume: { box: [0, 0, 10, 51, 0, 0, 0, 51, 0, 0, 0, 11] },
      refine: 'REPLACE',
      geometricError: 10000,
      children,
    },
  };
}

// ── manifest 读写与校验 ──────────────────────────────────────────────────────

/** 递归列出目录内全部文件（相对路径 posix，排序稳定；目录不存在返回 []）。 */
export function walkFiles(dir, base = dir) {
  if (!existsSync(dir)) return [];
  const out = [];
  for (const name of readdirSync(dir).sort()) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) out.push(...walkFiles(full, base));
    else out.push(slash(relative(base, full)));
  }
  return out;
}

/** 确定性 JSON（键排序），用于 params 全等比较。 */
function stableStringify(value) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const keys = Object.keys(value).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableStringify(value[k])}`).join(',')}}`;
}

/** 读取 manifest（缺失返回 null；存在但损坏则抛错，不静默）。 */
export function readManifest(dir) {
  const p = join(dir, 'manifest.json');
  if (!existsSync(p)) return null;
  return JSON.parse(readFileSync(p, 'utf8'));
}

/** 扫描目录（跳过 manifest.json 自身）并写 manifest.json。 */
export function writeManifest(dir, name, params) {
  const files = {};
  let totalBytes = 0;
  for (const rel of walkFiles(dir)) {
    if (rel === 'manifest.json') continue;
    const bytes = readFileSync(join(dir, rel));
    files[rel] = { bytes: bytes.length, sha256: sha256Bytes(bytes) };
    totalBytes += bytes.length;
  }
  const manifest = { schemaVersion: 1, name, params, files };
  writeFileSync(join(dir, 'manifest.json'), JSON.stringify(manifest, null, 1));
  return { manifest, totalBytes };
}

/**
 * 校验目录现有产物与 params 是否一致：params 全等 + 文件集合全等 +
 * 逐文件 bytes/sha256 一致。任何读/哈希异常都记入 reason（不静默）。
 */
export function verifyFixture(dir, params, name = null) {
  let manifest;
  try {
    manifest = readManifest(dir);
  } catch (err) {
    return { ok: false, reason: `manifest 解析失败: ${err.message}` };
  }
  if (manifest === null) return { ok: false, reason: 'manifest.json 不存在' };
  if (manifest.schemaVersion !== 1) return { ok: false, reason: `schemaVersion=${manifest.schemaVersion} ≠ 1` };
  if (name !== null && manifest.name !== name) return { ok: false, reason: `name=${manifest.name} ≠ ${name}` };
  if (manifest.params === undefined || stableStringify(manifest.params) !== stableStringify(params)) {
    return { ok: false, reason: 'params 与期望不一致' };
  }
  const expected = Object.keys(manifest.files ?? {}).sort();
  const actual = walkFiles(dir).filter((f) => f !== 'manifest.json');
  if (expected.length !== actual.length || expected.some((f, i) => f !== actual[i])) {
    return { ok: false, reason: `文件集合不一致（manifest ${expected.length} / 实际 ${actual.length}）` };
  }
  for (const rel of expected) {
    const meta = manifest.files[rel];
    let bytes;
    try {
      bytes = readFileSync(join(dir, rel));
    } catch (err) {
      return { ok: false, reason: `${rel} 读取失败: ${err.message}` };
    }
    if (bytes.length !== meta.bytes || sha256Bytes(bytes) !== meta.sha256) {
      return { ok: false, reason: `${rel} 内容与 manifest 不一致` };
    }
  }
  return { ok: true, reason: null, manifest };
}

/**
 * 通用 ensure：校验通过直接复用；否则整目录重建 → generate(dir) → 写 manifest。
 * @param {{ name: string, dir: string, params: object, force?: boolean,
 *           log?: (s: string) => void, generate: (dir: string) => (void | Promise<void>) }} opts
 * @returns {{ name, dir, generated: boolean, fileCount: number, totalBytes?: number, reason: string | null }}
 */
export async function ensureFixture(opts) {
  const { name, dir, params, force = false, log = () => {}, generate } = opts;
  if (!force) {
    const v = verifyFixture(dir, params, name);
    if (v.ok) {
      log(`[fixtures] ${name} 命中缓存（${Object.keys(v.manifest.files).length} 文件）`);
      return { name, dir, generated: false, fileCount: Object.keys(v.manifest.files).length, reason: null };
    }
    log(`[fixtures] ${name} 需重建：${v.reason}`);
  }
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  await generate(dir);
  const { manifest, totalBytes } = writeManifest(dir, name, params);
  const fileCount = Object.keys(manifest.files).length;
  log(`[fixtures] ${name} 已生成：${fileCount} 文件，${(totalBytes / 1024 / 1024).toFixed(1)} MB → ${dir}`);
  return { name, dir, generated: true, fileCount, totalBytes, reason: null };
}

// ── 夹具路径与各夹具 ensure 入口 ────────────────────────────────────────────

/** 夹具根目录 `<runDir>/fixtures/`。 */
export function fixturesRoot(runDir) {
  return join(runDir, 'fixtures');
}

/** 单个夹具目录 `<runDir>/fixtures/<name>/`。 */
export function fixtureDir(runDir, name) {
  return join(fixturesRoot(runDir), name);
}

/** 期望的 manifest params（与 ensure* 共用；单测直接比对）。 */
export function cityFixtureParams({ scale = DEFAULTS.cityScale, format = 'b3dm' } = {}) {
  return { scale, format };
}
export function pointsFixtureParams({
  tiles = DEFAULTS.pointTiles, pointsPerTile = DEFAULTS.pointsPerTile, seed = DEFAULTS.seed,
} = {}) {
  // palette 不是生成入参，只是配色版本标记：verifyFixture 用 params 全等判断缓存命中，
  // 改配色公式时必须同步改它，否则旧产物（亮度恒定的 v1 配色）会被误判为仍有效。
  return { tiles, pointsPerTile, seed, palette: 'z-lum-v2' };
}
export function splatsFixtureParams({
  count = DEFAULTS.splatCount, seed = DEFAULTS.seed, layout = 'mixed',
} = {}) {
  // palette 仅为配色版本标记（同 points-1m）：改配色公式后旧缓存必须失效。
  return { count, seed, layout, format: 'ply', palette: 'patch-v2' };
}

/**
 * city-b3dm / city-gltf：调用 scripts/buildSampleCityTileset.mjs（子进程，零重复实现）。
 * @param {{ runDir: string, scale?: number, format?: 'b3dm' | 'gltf', force?: boolean, log?: (s: string) => void }} opts
 */
export async function ensureCityFixture(opts) {
  const { runDir, scale = DEFAULTS.cityScale, format = 'b3dm', force = false, log = () => {} } = opts;
  if (format !== 'b3dm' && format !== 'gltf') throw new Error(`ensureCityFixture: format 应为 b3dm|gltf，收到 ${format}`);
  const name = format === 'gltf' ? 'city-gltf' : 'city-b3dm';
  const params = cityFixtureParams({ scale, format });
  return ensureFixture({
    name,
    dir: fixtureDir(runDir, name),
    params,
    force,
    log,
    generate(dir) {
      const cliArgs = [CITY_SCRIPT, '--out', dir, '--scale', String(scale)];
      if (format === 'gltf') cliArgs.push('--gltf-content');
      const res = spawnSync(process.execPath, cliArgs, { encoding: 'utf8' });
      if (res.stdout) for (const line of res.stdout.trim().split(/\r?\n/)) log(`[fixtures]   ${line}`);
      if (res.stderr) for (const line of res.stderr.trim().split(/\r?\n/)) log(`[fixtures]   ${line}`);
      if (res.error) throw new Error(`city 夹具生成启动失败: ${res.error.message}`);
      if (res.status !== 0) throw new Error(`buildSampleCityTileset 退出码 ${res.status}`);
    },
  });
}

/**
 * points-1m：4 × 262,144 规范 pnts（POSITION f32×3 + RGBA u8×4，约 16.8 MB 数据）+ tileset.json。
 * 固定 4 象限瓦片（与 buildPointsTileset 的 2×2 布局对应）；pointsPerTile 可调小供单测。
 * @param {{ runDir: string, tiles?: number, pointsPerTile?: number, seed?: number,
 *           force?: boolean, log?: (s: string) => void }} opts
 */
export async function ensurePointsFixture(opts) {
  const {
    runDir, tiles = DEFAULTS.pointTiles, pointsPerTile = DEFAULTS.pointsPerTile,
    seed = DEFAULTS.seed, force = false, log = () => {},
  } = opts;
  if (tiles !== 4) throw new Error(`ensurePointsFixture: tiles 固定为 4（2×2 象限），收到 ${tiles}`);
  const params = pointsFixtureParams({ tiles, pointsPerTile, seed });
  return ensureFixture({
    name: 'points-1m',
    dir: fixtureDir(runDir, 'points-1m'),
    params,
    force,
    log,
    generate(dir) {
      mkdirSync(join(dir, 'tiles'), { recursive: true });
      let total = 0;
      for (let k = 0; k < 4; k++) {
        const { positions, colors } = makePointsQuadrant({ count: pointsPerTile, seed, tileIndex: k });
        const { buffer, byteLength } = buildPntsBuffer({ positions, colors });
        writeFileSync(join(dir, 'tiles', `pnts_${k}.pnts`), Buffer.from(buffer));
        total += byteLength;
      }
      const tileset = buildPointsTileset(POINTS_SITE.lon, POINTS_SITE.lat);
      writeFileSync(join(dir, 'tileset.json'), JSON.stringify(tileset, null, 1));
      log(`[fixtures]   points: 4×${pointsPerTile} 点，pnts 共 ${(total / 1024 / 1024).toFixed(1)} MB`);
    },
  });
}

/**
 * splats-1m：确定性合成 1,048,576 高斯 → binary_little_endian PLY（约 56 MB）。
 * 纯 Node 生成（不进浏览器），页面走 SplatModel/SplatLayer 的 url 加载路径。
 * @param {{ runDir: string, count?: number, seed?: number, layout?: 'mixed' | 'grid',
 *           force?: boolean, log?: (s: string) => void }} opts
 */
export async function ensureSplatsFixture(opts) {
  const {
    runDir, count = DEFAULTS.splatCount, seed = DEFAULTS.seed, layout = 'mixed',
    force = false, log = () => {},
  } = opts;
  const params = splatsFixtureParams({ count, seed, layout });
  return ensureFixture({
    name: 'splats-1m',
    dir: fixtureDir(runDir, 'splats-1m'),
    params,
    force,
    log,
    generate(dir) {
      const raw = makeSyntheticSplats({ count, seed, layout });
      const summary = summarizeSplatRaw(raw);
      if (!summary.finite) throw new Error('ensureSplatsFixture: 合成数据含非有限值');
      const ply = encodeSplatPly(raw);
      writeFileSync(join(dir, 'splats-1m.ply'), ply);
      const b = summary.bounds;
      log(`[fixtures]   splats: ${summary.count} 高斯，PLY ${(ply.length / 1024 / 1024).toFixed(1)} MB，` +
        `bounds [${b.min.map((v) => v.toFixed(1))}]..[${b.max.map((v) => v.toFixed(1))}]，` +
        `scale ${summary.scale.min.toFixed(3)}..${summary.scale.max.toFixed(3)} m，` +
        `opacity ${summary.opacity.min.toFixed(2)}..${summary.opacity.max.toFixed(2)}`);
    },
  });
}

/**
 * 一次确保全部夹具（可按 only 过滤）。返回 { [name]: ensureResult }。
 * @param {{ runDir: string, force?: boolean, only?: string[] | null, log?: (s: string) => void }} opts
 */
export async function ensureAllFixtures(opts) {
  const { runDir, force = false, only = null, log = () => {} } = opts;
  const want = new Set(only && only.length > 0 ? only : FIXTURE_NAMES);
  const results = {};
  if (want.has('city-b3dm')) results['city-b3dm'] = await ensureCityFixture({ runDir, format: 'b3dm', force, log });
  if (want.has('city-gltf')) results['city-gltf'] = await ensureCityFixture({ runDir, format: 'gltf', force, log });
  if (want.has('points-1m')) results['points-1m'] = await ensurePointsFixture({ runDir, force, log });
  if (want.has('splats-1m')) results['splats-1m'] = await ensureSplatsFixture({ runDir, force, log });
  for (const name of want) {
    if (!FIXTURE_NAMES.includes(name)) throw new Error(`未知夹具名: ${name}（可选 ${FIXTURE_NAMES.join(', ')}）`);
  }
  return results;
}

// ── CLI（node scripts/bench/lib/fixtures.mjs --run-dir <dir> [--force] [--only a,b]）──

function usage() {
  return '用法: node scripts/bench/lib/fixtures.mjs --run-dir <dir> [--force] [--only city-b3dm,city-gltf,points-1m,splats-1m]';
}

/** 解析 CLI 参数（纯函数，供单测）。 */
export function parseCliArgs(argv) {
  let runDir = null;
  let force = false;
  let only = null;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--run-dir=') || a === '--run-dir') {
      const v = a === '--run-dir' ? argv[i + 1] : a.slice('--run-dir='.length);
      if (v === undefined || v === '') throw new Error('--run-dir 需要一个目录参数');
      runDir = v;
      if (a === '--run-dir') i += 1;
    } else if (a === '--force') {
      force = true;
    } else if (a.startsWith('--only=') || a === '--only') {
      const v = a === '--only' ? argv[i + 1] : a.slice('--only='.length);
      if (v === undefined || v === '') throw new Error('--only 需要逗号分隔的夹具名');
      only = v.split(',').map((s) => s.trim()).filter(Boolean);
      if (a === '--only') i += 1;
    } else if (a === '--help' || a === '-h') {
      return { help: true, runDir, force, only };
    } else {
      throw new Error(`未知参数: ${a}（${usage()}）`);
    }
  }
  return { help: false, runDir, force, only };
}

async function main(argv = process.argv.slice(2)) {
  const cli = parseCliArgs(argv);
  if (cli.help) {
    console.log(usage());
    return;
  }
  if (cli.runDir === null) throw new Error(`缺少 --run-dir（${usage()}）`);
  const absRunDir = resolve(process.cwd(), cli.runDir);
  const t0 = Date.now();
  const results = await ensureAllFixtures({
    runDir: absRunDir,
    force: cli.force,
    only: cli.only,
    log: (s) => console.log(s),
  });
  const names = Object.keys(results);
  const built = names.filter((n) => results[n].generated);
  console.log(`[fixtures] 完成：${built.length}/${names.length} 个重建，共 ${Date.now() - t0}ms → ${fixturesRoot(absRunDir)}`);
}

const IS_MAIN = process.argv[1] !== undefined
  && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (IS_MAIN) {
  main().catch((err) => {
    console.error(`[fixtures] 失败: ${err?.stack ?? err}`);
    process.exitCode = 1;
  });
}
