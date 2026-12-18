/**
 * compareCesium.spec.ts - pure-logic unit tests for compare-cesium.mjs and
 * cesium-fetch.mjs. No network, no browser, no vite, no npm pack: only temp dirs.
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { fileURLToPath } from 'node:url';
import {
  CESIUM_VERSION, CACHE_ROOT_REL, MARKER_NAME,
  parseIntegrity, computeSRI, integrityMatches, isPathInsideRoot, resolveBuildDir,
  parseNpmViewOutput, getCacheState, findEscapingEntries, buildTarExtractPlan,
} from '../../scripts/bench/cesium-fetch.mjs';
import {
  mean, median, p95, summarize, preferLibStats,
  resolveSafePath, createMountMiddleware,
  ecefToGeodetic, readRootBounds, computeCameraFromTileset, formatCam,
  parseArgs, decideSkip, resolveFixture, removeDirRetry,
  buildSideResult, aggregateSide, buildCompareRows, buildWorkloadTable, buildProbeTable,
  buildCompareMarkdown, buildViteConfigSource, SCENARIOS, SCENARIO_NAMES, CAVEATS,
} from '../../scripts/bench/compare-cesium.mjs';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const PAGES_DIR = path.join(REPO, 'scripts', 'bench', 'pages', 'cesium');

const WGS84_A = 6378137.0;
const WGS84_E2 = (1 / 298.257223563) * (2 - 1 / 298.257223563);

function tmpRoot(prefix = 'cmpces-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeSri(seed) {
  const bytes = Buffer.alloc(64);
  for (let i = 0; i < 64; i++) bytes[i] = (seed * 7 + i * 13) % 256;
  return 'sha512-' + bytes.toString('base64');
}

function geodeticToEcef(lonDeg, latDeg, h) {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  const s = Math.sin(lat);
  const N = WGS84_A / Math.sqrt(1 - WGS84_E2 * s * s);
  return [
    (N + h) * Math.cos(lat) * Math.cos(lon),
    (N + h) * Math.cos(lat) * Math.sin(lon),
    (N * (1 - WGS84_E2) + h) * s,
  ];
}

/** Column-major ENU->ECEF transform at (lon, lat, 0). */
function enuTransform(lonDeg, latDeg) {
  const lon = (lonDeg * Math.PI) / 180;
  const lat = (latDeg * Math.PI) / 180;
  const c = geodeticToEcef(lonDeg, latDeg, 0);
  const east = [-Math.sin(lon), Math.cos(lon), 0];
  const north = [-Math.sin(lat) * Math.cos(lon), -Math.sin(lat) * Math.sin(lon), Math.cos(lat)];
  const up = [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
  return [
    east[0], east[1], east[2], 0,
    north[0], north[1], north[2], 0,
    up[0], up[1], up[2], 0,
    c[0], c[1], c[2], 1,
  ];
}

function fakeTileset(hx, hy) {
  return {
    asset: { version: '1.0' },
    geometricError: 1000,
    root: {
      transform: enuTransform(114.4057, 30.507),
      boundingVolume: { box: [0, 0, 0, hx, 0, 0, 0, hy, 0, 0, 0, 60] },
      geometricError: 500,
    },
  };
}

function mkRepeat(over) {
  const base = {
    label: 't', ok: true, error: null, loadMs: 1000,
    metrics: {
      frame: { samples: 10, meanMs: 40, medianMs: 40, p95Ms: 55, minMs: 30, maxMs: 80 },
      cpu: { samples: 10, meanMs: 10, medianMs: 10, p95Ms: 15, minMs: 8, maxMs: 20 },
      gpu: null,
    },
    metricSources: { frame: 'raf', cpu: 'src', gpu: null },
    workload: { drawnTiles: 12, selectedTiles: 12, triangles: null, points: null, batches: null, tilesetStats: { drawn: 12 } },
    probes: { nonBgRatio: 0.5, variance: 10, means: [100, 110, 120], region: { source: 'webgpu-copyTextureToBuffer' } },
    state: { width: 1280, height: 720 },
    pageErrors: [], cdpErrors: [], cleanup: { profileRemoved: true }, wallMs: 5000,
  };
  return { ...base, ...over };
}

// ── stats ────────────────────────────────────────────────────────────────────

describe('stats (builtin + lib/stats.mjs compatibility)', () => {
  it('median: odd middle, even mean of middle two, filters non-finite', () => {
    expect(median([3, 1, 2])).toBe(2);
    expect(median([1, 2, 3, 4])).toBe(2.5);
    expect(median([1, NaN, 3, Infinity, 2])).toBe(2);
    expect(median([])).toBeNull();
    expect(median(null as any)).toBeNull();
  });

  it('p95: nearest-rank (ceil(0.95*n)-1), not interpolation', () => {
    const a = Array.from({ length: 20 }, (_, i) => i + 1); // 1..20
    expect(p95(a)).toBe(19); // ceil(19)=19 -> index 18 -> value 19
    expect(p95([1, 2, 3, 4])).toBe(4); // ceil(3.8)=4 -> index 3
  });

  it('p95 for 100 samples equals sorted[ceil(0.95*100)-1]', () => {
    const b = Array.from({ length: 100 }, (_, i) => i + 1);
    expect(p95(b)).toBe(b[Math.ceil(0.95 * 100) - 1]);
    expect(p95(b)).toBe(95);
  });

  it('mean filters non-finite; summarize rounds and reports samples', () => {
    expect(mean([1, 2, 'x' as any, NaN, 3])).toBe(2);
    const s = summarize([4, 1, 3, 2, NaN, 5]);
    expect(s).toEqual({ samples: 5, meanMs: 3, medianMs: 3, p95Ms: 5, minMs: 1, maxMs: 5 });
    expect(summarize([])).toBeNull();
    expect(summarize([NaN])).toBeNull();
  });

  it('preferLibStats() switches summarize to lib/stats.mjs with identical results', async () => {
    const src = await preferLibStats();
    expect(src).toBe('lib/stats.mjs');
    const raw = [12.345, 9.876, 11.1, 20.5, 8.2, 13.7, 9.9];
    const s = summarize(raw);
    const lib = await import('../../scripts/bench/lib/stats.mjs');
    expect(s!.medianMs).toBeCloseTo(lib.median(raw), 3);
    expect(s!.p95Ms).toBeCloseTo(lib.p95(raw), 3);
    expect(s!.meanMs).toBeCloseTo(lib.mean(raw), 3);
    expect(median(raw)).toBe(lib.median(raw));
    expect(p95(raw)).toBe(lib.p95(raw));
  });
});

// ── cesium-fetch pure logic ──────────────────────────────────────────────────

describe('cesium-fetch: integrity / npm view / build dir / cache state', () => {
  it('parseIntegrity accepts a valid single sha512 SRI and rejects others', () => {
    const sri = makeSri(1);
    const parsed = parseIntegrity(sri);
    expect(parsed).toEqual({ algorithm: 'sha512', digest: sri.slice('sha512-'.length) });
    expect(parseIntegrity('sha256-' + Buffer.alloc(32, 1).toString('base64'))).toBeNull();
    expect(parseIntegrity('sha512-AAAA')).toBeNull(); // wrong digest length
    expect(parseIntegrity('sha512-!!!notbase64!!!')).toBeNull();
    expect(parseIntegrity('')).toBeNull();
    expect(parseIntegrity(null)).toBeNull();
  });

  it('parseIntegrity tolerates multi-entry SRI (first valid sha512)', () => {
    const good = makeSri(2);
    expect(parseIntegrity('sha256-' + Buffer.alloc(32, 2).toString('base64') + ' ' + good)).toEqual(
      { algorithm: 'sha512', digest: good.slice('sha512-'.length) },
    );
    const good2 = makeSri(3);
    expect(parseIntegrity(good + ' ' + good2)).toEqual(
      { algorithm: 'sha512', digest: good.slice('sha512-'.length) },
    );
  });

  it('computeSRI matches parseIntegrity digest and integrityMatches compares', () => {
    const data = Buffer.from('cesium-tarball-bytes');
    const sri = computeSRI(data);
    expect(sri.startsWith('sha512-')).toBe(true);
    const again = computeSRI(Buffer.from('cesium-tarball-bytes'));
    expect(again).toBe(sri);
    expect(integrityMatches(sri, sri)).toBe(true);
    expect(integrityMatches(sri, makeSri(9))).toBe(false);
    expect(integrityMatches(makeSri(1), makeSri(1) + ' ' + makeSri(2))).toBe(true);
    expect(integrityMatches('', sri)).toBe(false);
  });

  it('resolveBuildDir prefers Build/Cesium, then CesiumUnminified, then scans Build/*', () => {
    const root = tmpRoot();
    try {
      expect(resolveBuildDir(root)).toBeNull();
      fs.mkdirSync(path.join(root, 'Build', 'Custom'), { recursive: true });
      fs.writeFileSync(path.join(root, 'Build', 'Custom', 'Cesium.js'), '//x');
      expect(resolveBuildDir(root)).toBe('Build/Custom');
      fs.mkdirSync(path.join(root, 'Build', 'CesiumUnminified'), { recursive: true });
      fs.writeFileSync(path.join(root, 'Build', 'CesiumUnminified', 'Cesium.js'), '//x');
      expect(resolveBuildDir(root)).toBe('Build/CesiumUnminified');
      fs.mkdirSync(path.join(root, 'Build', 'Cesium'), { recursive: true });
      fs.writeFileSync(path.join(root, 'Build', 'Cesium', 'Cesium.js'), '//x');
      expect(resolveBuildDir(root)).toBe('Build/Cesium');
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('parseNpmViewOutput handles nested dist object, dotted keys, garbage', () => {
    const sri = makeSri(4);
    const nested = JSON.stringify({ dist: { integrity: sri, tarball: 'https://example.test/cesium.tgz' } });
    expect(parseNpmViewOutput(nested)).toEqual({ integrity: sri, tarball: 'https://example.test/cesium.tgz' });
    const dotted = JSON.stringify({ 'dist.integrity': sri, 'dist.tarball': 'https://example.test/d.tgz' });
    expect(parseNpmViewOutput(dotted)).toEqual({ integrity: sri, tarball: 'https://example.test/d.tgz' });
    expect(parseNpmViewOutput('npm error not found')).toEqual({ integrity: null, tarball: null });
    expect(parseNpmViewOutput('')).toEqual({ integrity: null, tarball: null });
  });

  it('getCacheState: missing dir -> missing; bad marker -> invalid; valid fake cache -> valid', () => {
    const root = tmpRoot();
    try {
      expect(getCacheState(root, CESIUM_VERSION).status).toBe('missing');
      const dir = path.join(root, `cesium-${CESIUM_VERSION}`);
      fs.mkdirSync(dir, { recursive: true });
      expect(getCacheState(root, CESIUM_VERSION).status).toBe('invalid'); // no marker
      fs.writeFileSync(path.join(dir, MARKER_NAME), '{not json');
      expect(getCacheState(root, CESIUM_VERSION).status).toBe('invalid');
      fs.writeFileSync(path.join(dir, MARKER_NAME), JSON.stringify({
        name: 'cesium', version: '0.0.1', integrity: makeSri(5), buildDir: 'Build/Cesium',
      }));
      const mismatch = getCacheState(root, CESIUM_VERSION);
      expect(mismatch.status).toBe('invalid');
      expect(String(mismatch.reason)).toContain('version-mismatch');
      fs.writeFileSync(path.join(dir, MARKER_NAME), JSON.stringify({
        name: 'cesium', version: CESIUM_VERSION, integrity: makeSri(5), buildDir: 'Build/Cesium',
      }));
      expect(getCacheState(root, CESIUM_VERSION).status).toBe('invalid'); // build dir absent
      fs.mkdirSync(path.join(dir, 'Build', 'Cesium'), { recursive: true });
      fs.writeFileSync(path.join(dir, 'Build', 'Cesium', 'Cesium.js'), '// fake build');
      const ok = getCacheState(root, CESIUM_VERSION);
      expect(ok.status).toBe('valid');
      expect(ok.buildDir).toBe(path.join(dir, 'Build', 'Cesium'));
      expect(ok.marker!.version).toBe(CESIUM_VERSION);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('isPathInsideRoot / findEscapingEntries: normal tree is clean, outside is flagged', () => {
    const root = tmpRoot();
    try {
      const inner = path.join(root, 'a', 'b.txt');
      fs.mkdirSync(path.dirname(inner), { recursive: true });
      fs.writeFileSync(inner, 'x');
      expect(isPathInsideRoot(root, inner)).toBe(true);
      expect(isPathInsideRoot(root, path.join(root, '..', 'outside.txt'))).toBe(false);
      expect(findEscapingEntries(root)).toEqual([]);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('buildTarExtractPlan uses only relative names (no drive letters, no shell)', () => {
    for (const [tgz, stage] of [
      ['D:\\work\\CesiumGPU\\.omc\\tmp\\bench-cesium\\.work-1\\pack\\cesium-1.148.1.tgz', 'D:\\work\\CesiumGPU\\.omc\\tmp\\bench-cesium\\.work-1\\stage'],
      ['/tmp/bench/pack/cesium.tgz', '/tmp/bench/stage'],
    ]) {
      const plan = buildTarExtractPlan(tgz, stage);
      expect(plan.tarName).toBe('package.tgz');
      expect(plan.tgzInStage).toBe(path.join(stage, 'package.tgz'));
      expect(plan.args).toEqual(['-xzf', 'package.tgz']);
      const joined = plan.args.join(' ');
      expect(joined).not.toContain(':');
      expect(joined).not.toContain('\\');
      expect(joined).not.toContain('/');
      expect(plan.args.every((a) => !path.isAbsolute(a))).toBe(true);
      expect(plan.args).not.toContain('--force-local');
    }
  });
});

// ── static mounts: traversal rejection ──────────────────────────────────────

describe('static mounts: traversal rejection', () => {
  it('resolveSafePath rejects escapes and NUL, accepts inside', () => {
    const root = path.resolve(os.tmpdir(), 'mount-root');
    expect(resolveSafePath(root, 'a/b.json')).toBe(path.join(root, 'a', 'b.json'));
    expect(resolveSafePath(root, '/a/b.json')).toBe(path.join(root, 'a', 'b.json'));
    expect(resolveSafePath(root, '../secret.txt')).toBeNull();
    expect(resolveSafePath(root, 'a/../../secret.txt')).toBeNull();
    expect(resolveSafePath(root, path.join('..', '..', 'etc', 'passwd'))).toBeNull();
    if (process.platform === 'win32') {
      expect(resolveSafePath(root, '..\\secret.txt')).toBeNull();
      expect(resolveSafePath(root, 'D:/Windows/win.ini')).toBeNull();
    }
    expect(resolveSafePath(root, 'a\0b')).toBeNull();
    expect(resolveSafePath(root, 'a/./b/../c')).toBe(path.join(root, 'a', 'c'));
    expect(resolveSafePath(null as any, 'a')).toBeNull();
    expect(resolveSafePath(root, null as any)).toBeNull();
  });

  it('middleware serves mounted files and blocks encoded traversal over HTTP', async () => {
    const base = tmpRoot();
    const mountRoot = path.join(base, 'fixtures');
    fs.mkdirSync(path.join(mountRoot, 'sub'), { recursive: true });
    fs.writeFileSync(path.join(mountRoot, 'sub', 'a.json'), '{"ok":true}');
    fs.writeFileSync(path.join(base, 'secret.txt'), 'TOP-SECRET');
    const mw = createMountMiddleware([{ prefix: '/fixtures', root: mountRoot }]);
    const server = http.createServer((req, res) => {
      mw(req, res, () => { res.writeHead(418); res.end('next'); });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
    const port = (server.address() as any).port;
    const origin = `http://127.0.0.1:${port}`;
    try {
      const okRes = await fetch(`${origin}/fixtures/sub/a.json`);
      expect(okRes.status).toBe(200);
      expect(okRes.headers.get('content-type')).toContain('application/json');
      expect(await okRes.text()).toBe('{"ok":true}');
      expect((await fetch(`${origin}/fixtures/sub/none.json`)).status).toBe(404);
      expect((await fetch(`${origin}/other`)).status).toBe(418);
      // Send raw request targets: fetch()/URL normalizes %2e%2e into `..` and
      // collapses the path before it reaches the server, so traversal probes
      // must bypass WHATWG URL normalization to actually hit the middleware.
      const rawGet = (rawPath: string) => new Promise<{ status: number; body: string }>((resolve, reject) => {
        const req = http.request({ host: '127.0.0.1', port, path: rawPath, method: 'GET' }, (res) => {
          let body = '';
          res.setEncoding('utf8');
          res.on('data', (d) => { body += d; });
          res.on('end', () => resolve({ status: res.statusCode || 0, body }));
        });
        req.on('error', reject);
        req.end();
      });
      for (const p of [
        '/fixtures/%2e%2e/secret.txt',
        '/fixtures/../secret.txt',
        '/fixtures/%2e%2e%2fsecret.txt',
        '/fixtures/sub/%2e%2e/%2e%2e/secret.txt',
        '/fixtures/..%5csecret.txt',
        '/fixtures/%2e%2e%5csecret.txt',
      ]) {
        const r = await rawGet(p);
        expect(r.body).not.toContain('TOP-SECRET');
        expect([400, 403, 404]).toContain(r.status);
      }
      const bad = await rawGet('/fixtures/%E0%A4%A');
      expect(bad.status).toBe(400);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      fs.rmSync(base, { recursive: true, force: true });
    }
  });
});

// ── geodetic + camera derivation ────────────────────────────────────────────

describe('geodetic + camera derivation', () => {
  it('ecefToGeodetic round-trips WGS84 geodetic -> ECEF', () => {
    for (const [lon, lat, h] of [[0, 0, 100], [114.4, 30.5, 100], [-73.9, -40.7, 2500], [10, 89.5, 500]]) {
      const [x, y, z] = geodeticToEcef(lon, lat, h);
      const g = ecefToGeodetic(x, y, z);
      expect(g.lon).toBeCloseTo(lon, 7);
      expect(g.lat).toBeCloseTo(lat, 7);
      expect(g.height).toBeCloseTo(h, 2);
    }
  });

  it('readRootBounds reads ENU transform + box half extents into ECEF center', () => {
    const ts = fakeTileset(3200, 4000);
    const b = readRootBounds(ts)!;
    expect(b).not.toBeNull();
    expect(b.halfExtents[0]).toBeCloseTo(3200, 6);
    expect(b.halfExtents[1]).toBeCloseTo(4000, 6);
    expect(b.halfExtents[2]).toBeCloseTo(60, 6);
    const c = geodeticToEcef(114.4057, 30.507, 0);
    expect(b.centerEcef[0]).toBeCloseTo(c[0], 3);
    expect(b.centerEcef[1]).toBeCloseTo(c[1], 3);
    expect(b.centerEcef[2]).toBeCloseTo(c[2], 3);
    expect(readRootBounds({ root: {} })).toBeNull();
  });

  it('city camera: south of center, pitch -35, box fully inside 60deg horizontal fov', () => {
    const hx = 3200;
    const hy = 4000;
    const cam = computeCameraFromTileset(fakeTileset(hx, hy), { mode: 'city' });
    expect(cam.pitchDeg).toBe(-35);
    expect(cam.headingDeg).toBe(0);
    expect(cam.lon).toBeCloseTo(114.4057, 3);
    expect(cam.lat).toBeLessThan(30.507);
    const h = cam.height;
    const tanH = Math.tan(Math.PI / 6);
    const tanV = tanH * (720 / 1280);
    const halfFov = Math.atan(tanV);
    const pitch = (35 * Math.PI) / 180;
    const groundOffset = 1 / Math.tan(pitch);
    const southMargin = h * (groundOffset - 1 / Math.tan(pitch + halfFov));
    const northMargin = h * (1 / Math.tan(pitch - halfFov) - groundOffset);
    const halfWidth = (h / Math.sin(pitch)) * tanH;
    expect(southMargin).toBeGreaterThanOrEqual(hy - 1e-6);
    expect(northMargin).toBeGreaterThanOrEqual(hy - 1e-6);
    expect(halfWidth).toBeGreaterThanOrEqual(hx - 1e-6);
    expect(h).toBeGreaterThan(4500); // scale-2 box needs more than the 4500 floor
    const degPerM = 1 / 110900;
    expect(30.507 - cam.lat).toBeCloseTo(groundOffset * h * degPerM, 3);
  });

  it('points camera: straight down over center, height fits box with 10% margin', () => {
    const hx = 1000;
    const hy = 1000;
    const cam = computeCameraFromTileset(fakeTileset(hx, hy), { mode: 'points' });
    expect(cam.pitchDeg).toBe(-89.5);
    expect(cam.headingDeg).toBe(0);
    expect(cam.lat).toBeCloseTo(30.507, 3);
    expect(cam.lon).toBeCloseTo(114.4057, 3);
    const tanH = Math.tan(Math.PI / 6);
    const tanV = tanH * (720 / 1280);
    const need = 1.1 * Math.max(hx / tanH, hy / tanV);
    expect(cam.height).toBeGreaterThanOrEqual(need - 0.01);
    expect(cam.height).toBeLessThanOrEqual(need + 0.5);
  });

  it('fallback camera without box; formatCam joins the five numbers', () => {
    const city = computeCameraFromTileset({ root: {} }, { mode: 'city' });
    expect(city).toEqual({ lon: 114.422, lat: 30.525, height: 4500, headingDeg: 0, pitchDeg: -35 });
    expect(formatCam(city)).toBe('114.422,30.525,4500,0,-35');
    const pts = computeCameraFromTileset({ root: {} }, { mode: 'points' });
    expect(pts.pitchDeg).toBe(-89.5);
    expect(pts.height).toBe(1200);
  });
});

// ── aggregation, comparison rows, markdown ─────────────────────────────────

describe('aggregation, comparison rows, markdown', () => {
  it('buildSideResult summarizes frame/cpu/gpu raw arrays and keeps sources', () => {
    const out = buildSideResult({
      readyInfo: { loadMs: 1234.5678, readyInfo: { criterion: 'x' } },
      sample: {
        frameMs: [40, 42, 38, 100, 36], cpuMs: [5, 6, 7], gpuMs: null,
        cpuSource: 'scene.render-wrap', gpuSource: null,
        workload: { drawnTiles: 3 }, probes: { nonBgRatio: 0.4 }, state: { width: 1280 },
      },
      pageErrors: [], cdpErrors: [],
    });
    expect(out.loadMs).toBe(1234.5678);
    expect(out.metrics.frame.medianMs).toBe(40);
    expect(out.metrics.frame.p95Ms).toBe(100);
    expect(out.metrics.cpu.medianMs).toBe(6);
    expect(out.metrics.gpu).toBeNull();
    expect(out.metricSources.cpu).toBe('scene.render-wrap');
    expect(out.readyInfo).toEqual({ criterion: 'x' });
  });

  it('aggregateSide: median across repeats, ranges, failure propagation, empty', () => {
    const a = mkRepeat({ label: 'r1', loadMs: 900 });
    const b = mkRepeat({
      label: 'r2', loadMs: 1100,
      metrics: {
        frame: { samples: 10, meanMs: 45, medianMs: 50, p95Ms: 70, minMs: 35, maxMs: 90 },
        cpu: { samples: 10, meanMs: 12, medianMs: 12, p95Ms: 18, minMs: 9, maxMs: 25 },
        gpu: null,
      },
    });
    const agg = aggregateSide([a, b]);
    expect(agg.ok).toBe(true);
    expect(agg.repeats).toBe(2);
    expect(agg.metrics.frame.median!.medianMs).toBe(45);
    expect(agg.metrics.frame.median!.minMs).toBe(40);
    expect(agg.metrics.frame.median!.maxMs).toBe(50);
    expect(agg.metrics.frame.median!.values).toEqual([40, 50]);
    expect(agg.load!.medianMs).toBe(1000);
    expect(agg.repeatDetails.length).toBe(2);

    const failed = aggregateSide([a, mkRepeat({ label: 'r2', ok: false, error: 'boom' })]);
    expect(failed.ok).toBe(false);
    expect(failed.error).toBe('boom');
    expect(failed.metrics.frame.median!.values).toEqual([40]); // only ok repeats aggregated

    const empty = aggregateSide([]);
    expect(empty.ok).toBe(false);
    expect(empty.metrics.frame.median).toBeNull();
  });

  it('buildCompareRows computes ratio and ranges; null when a side is missing', () => {
    const eng = aggregateSide([mkRepeat({ loadMs: 800 })]);
    const cesAgg = aggregateSide([mkRepeat({
      loadMs: 1600,
      metrics: {
        frame: { samples: 10, meanMs: 80, medianMs: 80, p95Ms: 100, minMs: 70, maxMs: 120 },
        cpu: { samples: 10, meanMs: 20, medianMs: 20, p95Ms: 30, minMs: 15, maxMs: 40 },
        gpu: null,
      },
    })]);
    const rows = buildCompareRows({ cesiumgpu: eng, cesiumjs: cesAgg });
    expect(rows.length).toBe(5);
    const frame = rows.find((r: any) => r.metric === 'frame.medianMs')!;
    expect(frame.cesiumgpuMs).toBe(40);
    expect(frame.cesiumjsMs).toBe(80);
    expect(frame.ratioGpuOverJs).toBe(0.5);
    const load = rows.find((r: any) => r.metric === 'load.ms')!;
    expect(load.ratioGpuOverJs).toBe(0.5);

    const badCes = aggregateSide([mkRepeat({ ok: false, error: 'fail', metrics: { frame: null, cpu: null, gpu: null } })]);
    const onlyEng = buildCompareRows({ cesiumgpu: eng, cesiumjs: badCes });
    const f2 = onlyEng.find((r: any) => r.metric === 'frame.medianMs')!;
    expect(f2.cesiumjsMs).toBeNull();
    expect(f2.ratioGpuOverJs).toBeNull();
  });

  it('buildWorkloadTable / buildProbeTable tolerate missing sides and serialize stats', () => {
    const sides = {
      cesiumgpu: {
        workload: {
          drawnTiles: 12, selectedTiles: 14, triangles: null, points: 1048576, batches: 4,
          tilesetStats: { drawn: 12, failed: 0 },
        },
        probes: { nonBgRatio: 0.42, variance: 123.456, means: [100, 110, 120], region: { source: 'webgpu-copyTextureToBuffer' } },
      },
      cesiumjs: {
        workload: { visibleTiles: null, triangles: null, points: 1048576, tilesLoaded: true, statistics: { selected: 16 } },
        probes: { error: 'no webgl2' },
      },
    };
    const wl = buildWorkloadTable(sides);
    expect(wl.find((r: any) => r.field === 'points')).toEqual({ field: 'points', engine: '1048576', cesium: '1048576' });
    expect(wl.find((r: any) => r.field === 'selected tiles')!.cesium).toBe('16');
    expect(wl.find((r: any) => r.field === 'drawn/visible tiles')!.engine).toBe('12');
    const pr = buildProbeTable(sides);
    expect(pr.find((r: any) => r.field === 'nonBgRatio')!.engine).toBe('0.4200');
    expect(pr.find((r: any) => r.field === 'nonBgRatio')!.cesium).toBe('error: no webgl2');
    expect(pr.find((r: any) => r.field === 'source')!.engine).toBe('webgpu-copyTextureToBuffer');
    expect(buildProbeTable({}).length).toBe(4);
  });

  it('buildCompareMarkdown renders header, table, gpu note, caveats and check failures', () => {
    const eng = aggregateSide([mkRepeat({ loadMs: 800 })]);
    const cesAgg = aggregateSide([mkRepeat({
      loadMs: 1600,
      metrics: {
        frame: { samples: 10, meanMs: 80, medianMs: 80, p95Ms: 100, minMs: 70, maxMs: 120 },
        cpu: { samples: 10, meanMs: 20, medianMs: 20, p95Ms: 30, minMs: 15, maxMs: 40 },
        gpu: null,
      },
    })]);
    const compare = {
      runId: '20261218-120000', startedAt: '2026-12-18T04:00:00.000Z', durationMs: 42000,
      git: { commit: 'abc123', dirty: false },
      env: { node: 'v25.9.0', platform: 'win32 10', cpuModel: 'TestCPU', cpuCores: 8 },
      cesium: { version: CESIUM_VERSION, source: 'cache', integrity: makeSri(1) },
      config: { warmupFrames: null, sampleFrames: 300, repeat: 1, viewport: { width: 1280, height: 720, dpr: 1 } },
      scenarios: [{
        name: 'cmp-city-tiles', ok: true, error: null,
        fixture: { dir: '.omc/tmp/bench/fixtures/city-b3dm', tileset: '/fixtures/city-b3dm/tileset.json', variant: 'b3dm' },
        camera: { lon: 114.4057, lat: 30.42, height: 6408, headingDeg: 0, pitchDeg: -35 },
        warmupFrames: 240,
        rows: buildCompareRows({ cesiumgpu: eng, cesiumjs: cesAgg }),
        gpuNote: { engine: null, cesium: null, note: 'GPU timestamp 只有 CesiumGPU 侧可测' },
        workloadTable: buildWorkloadTable({ cesiumgpu: eng, cesiumjs: cesAgg }),
        probeTable: buildProbeTable({ cesiumgpu: eng, cesiumjs: cesAgg }),
        notes: ['note-a'],
      }],
      caveats: CAVEATS,
      check: { ok: false, skipped: false, failures: ['cmp-points-1m: cesiumjs: timeout'], warnings: ['w1'] },
    };
    const md = buildCompareMarkdown(compare);
    expect(md).toContain('# CesiumGPU vs CesiumJS 同机性能对比');
    expect(md).toContain('## 场景 cmp-city-tiles');
    expect(md).toContain('| frame.medianMs | 40.00 | 80.00 | 0.500 |');
    expect(md).toContain('WebGPU');
    expect(md).toContain('WebGL2');
    expect(md).toContain('GPU 时间戳：CesiumGPU=未启用/不可用');
    expect(md).toContain('- 注：note-a');
    expect(md).toContain('## 口径与局限');
    expect(md).toContain('1. WebGPU（CesiumGPU，延迟 G-Buffer）');
    expect(md).toContain('- FAIL: cmp-points-1m: cesiumjs: timeout');
    expect(md).toContain('- WARN: w1');

    const skippedMd = buildCompareMarkdown({
      runId: 'x', skipped: true, skipReason: 'cesium-cache-missing',
      check: { ok: true, skipped: true, failures: [], warnings: [] },
    });
    expect(skippedMd).toContain('**跳过**：cesium-cache-missing');
  });
});

// ── args / skip / fixtures ──────────────────────────────────────────────────

describe('args / skip / fixtures', () => {
  it('parseArgs defaults and overrides; bad args throw', () => {
    const d = parseArgs([]);
    expect(d.frames).toBe(300);
    expect(d.repeat).toBe(1);
    expect(d.warmup).toBeNull();
    expect(d.scenes).toEqual(SCENARIO_NAMES);
    expect(d.offline).toBe(false);
    expect(d.json).toBe(false);
    expect(d.cityVariant).toBe('auto');
    const o = parseArgs(['--offline', '--frames', '150', '--warmup', '60', '--repeat', '3',
      '--scene', 'cmp-points-1m,cmp-city-tiles', '--json', '--city-variant', 'gltf', '--out', 'x']);
    expect(o).toMatchObject({ offline: true, frames: 150, warmup: 60, repeat: 3, json: true, cityVariant: 'gltf', out: 'x' });
    expect(o.scenes).toEqual(['cmp-points-1m', 'cmp-city-tiles']);
    expect(() => parseArgs(['--frames', '0'])).toThrow();
    expect(() => parseArgs(['--frames'])).toThrow();
    expect(() => parseArgs(['--bogus'])).toThrow();
    expect(() => parseArgs(['--scene', 'nope'])).toThrow();
    expect(() => parseArgs(['--city-variant', 'obj'])).toThrow();
  });

  it('decideSkip: offline + missing/invalid skips; valid cache or online does not', () => {
    expect(decideSkip({ offline: true, cacheState: { status: 'missing' } })).toEqual({ skip: true, reason: 'cesium-cache-missing' });
    expect(decideSkip({ offline: true, cacheState: { status: 'invalid' } }).skip).toBe(true);
    expect(decideSkip({ offline: true, cacheState: { status: 'valid' } }).skip).toBe(false);
    expect(decideSkip({ offline: false, cacheState: { status: 'missing' } }).skip).toBe(false);
    expect(decideSkip({ offline: false, cacheState: null }).skip).toBe(false);
  });

  it('resolveFixture picks city-b3dm -> city-gltf fallback and respects --city-variant', () => {
    const dir = tmpRoot();
    try {
      expect(resolveFixture('cmp-city-tiles', dir, 'auto')).toBeNull();
      fs.mkdirSync(path.join(dir, 'city-gltf'), { recursive: true });
      fs.writeFileSync(path.join(dir, 'city-gltf', 'tileset.json'), '{}');
      const g = resolveFixture('cmp-city-tiles', dir, 'auto')!;
      expect(g.variant).toBe('gltf');
      expect(g.urlPath).toBe('/fixtures/city-gltf/tileset.json');
      expect(resolveFixture('cmp-city-tiles', dir, 'b3dm')).toBeNull();
      fs.mkdirSync(path.join(dir, 'city-b3dm'), { recursive: true });
      fs.writeFileSync(path.join(dir, 'city-b3dm', 'tileset.json'), '{}');
      expect(resolveFixture('cmp-city-tiles', dir, 'auto')!.variant).toBe('b3dm');
      expect(resolveFixture('cmp-city-tiles', dir, 'gltf')!.variant).toBe('gltf');
      expect(resolveFixture('cmp-points-1m', dir, 'auto')).toBeNull();
      fs.mkdirSync(path.join(dir, 'points-1m'), { recursive: true });
      fs.writeFileSync(path.join(dir, 'points-1m', 'tileset.json'), '{}');
      const p = resolveFixture('cmp-points-1m', dir, 'auto')!;
      expect(p.urlPath).toBe('/fixtures/points-1m/tileset.json');
      expect(p.variant).toBeNull();
      expect(resolveFixture('nope', dir, 'auto')).toBeNull();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('buildViteConfigSource wires pages root, mounts, wgsl loader, draco alias', () => {
    const src = buildViteConfigSource({
      pagesRoot: path.join(REPO, 'scripts', 'bench'),
      mounts: [{ prefix: '/fixtures/', root: 'X:/fix' }],
      repoRoot: REPO,
    });
    expect(src).toContain("appType: 'mpa'");
    expect(src).toContain('benchMountPlugin');
    expect(src).toContain('bench-wgsl-loader');
    expect(src).toContain('draco3dgltf');
    expect(src).toContain(JSON.stringify('/fixtures/'));
    expect(src).toContain('noDiscovery: true');
    expect(src).toContain('hmr: false');
    expect(src).toContain('/scripts/bench');
  });

  it('removeDirRetry removes a temp tree and tolerates missing dirs', async () => {
    const dir = tmpRoot();
    fs.writeFileSync(path.join(dir, 'f.txt'), 'x');
    expect((await removeDirRetry(dir, 3, 10)).removed).toBe(true);
    expect(fs.existsSync(dir)).toBe(false);
    expect((await removeDirRetry(dir, 3, 10)).removed).toBe(true);
  });
});

// ── compare pages (static contract checks; no browser) ─────────────────────

describe('compare pages (static contract checks)', () => {
  const read = (f: string) => fs.readFileSync(path.join(PAGES_DIR, f), 'utf8');
  const htmlPages: Array<[string, string]> = [
    ['cmp-city-tiles-cesium.html', 'bench-common.js'],
    ['cmp-points-1m-cesium.html', 'bench-common.js'],
    ['cmp-city-tiles-engine.html', 'cmp-engine-common.js'],
    ['cmp-points-1m-engine.html', 'cmp-engine-common.js'],
  ];

  it('all four pages exist, set __benchStart, and mount #cesiumContainer', () => {
    for (const [file, helper] of htmlPages) {
      const t = read(file);
      expect(t).toContain('window.__benchStart');
      expect(t).toContain('id="cesiumContainer"');
      expect(t).toContain(helper);
    }
  });

  it('CesiumJS pages load the cached UMD build via /cesium-build/ and its CSS', () => {
    for (const file of ['cmp-city-tiles-cesium.html', 'cmp-points-1m-cesium.html']) {
      const t = read(file);
      expect(t).toContain("window.CESIUM_BASE_URL = '/cesium-build/'");
      expect(t).toContain('src="/cesium-build/Cesium.js"');
      expect(t).toContain('/cesium-build/Widgets/widgets.css');
      expect(t).toContain('src="bench-common.js"');
    }
  });

  it('engine pages boot the right scene kind via ES module', () => {
    expect(read('cmp-city-tiles-engine.html')).toContain("bootEngineBench('city')");
    expect(read('cmp-points-1m-engine.html')).toContain("bootEngineBench('points')");
    expect(read('cmp-city-tiles-engine.html')).toContain('type="module"');
  });

  it('bench-common.js (CesiumJS): __bench protocol, flags off, probe formula, ready criterion', () => {
    const t = read('bench-common.js');
    for (const needle of [
      'window.__bench = {', 'sample: sample', 'window.__errors',
      'Cesium3DTileset.fromUrl', 'pointCloudShading', 'attenuation: false',
      'tilesLoaded', 'tileset.statistics', 'maximumScreenSpaceError: 16',
      'postProcessStages.fxaa', 'skyBox', 'skyAtmosphere', 'fog', 'showGroundAtmosphere',
      'globe.baseColor', 'screenSpaceCameraController', 'requestRenderMode: false',
      "getContext('webgl2')", 'readPixels',
      '0.299 * r + 0.587 * g + 0.114 * b', 'cpuSource', 'preRender', 'postRender',
      'rafIntervals', 'requestAnimationFrame',
    ]) expect(t).toContain(needle);
  });

  it('cmp-engine-common.js (engine): Tileset3D, render-wrap timing, GPU probe, engineUrl', () => {
    const t = read('cmp-engine-common.js');
    for (const needle of [
      'export async function bootEngineBench', 'window.__bench = bench', 'sample: sample',
      'window.__errors', 'new engine.Viewer', 'await viewer.initialize()',
      'new engine.Tileset3D', 'maximumSseError: 16', 'pointSizePx', 'pointAttenuation = false',
      'viewer.preRender', 'tileset.update', 'scene.render', 'scene.frameHooks',
      'copyTextureToBuffer', 'gpuCanvas.getCurrentTexture()', 'analyzePixels',
      '0.299 * r + 0.587 * g + 0.114 * b', "getContext('webgpu')", 'engineUrl',
      // M5 / M6 / L11：gpuTiming 开启、gpuTimingSupported 判据、共同视觉设定、taa 真实状态
      'gpuTiming: true', 'gpuTimingSupported === true',
      'globe.enableLighting = false', 'new engine.Color(0, 0, 0, 1)',
      'scene.postProcess.enabled = false', 'scene.shadow.enabled = false', 'scene.taa.enabled = false',
      'taaControllerExists', 'gpuMs && gpuMs.length > 0',
    ]) expect(t).toContain(needle);
  });

  it('SCENARIOS map to existing page files and CAVEATS covers required limitations', () => {
    for (const name of SCENARIO_NAMES) {
      const sc = SCENARIOS[name];
      expect(fs.existsSync(path.join(REPO, 'scripts', 'bench', ...sc.enginePage.split('/').filter(Boolean)))).toBe(true);
      expect(fs.existsSync(path.join(REPO, 'scripts', 'bench', ...sc.cesiumPage.split('/').filter(Boolean)))).toBe(true);
    }
    const all = CAVEATS.join('\n');
    for (const k of ['WebGPU', 'WebGL2', 'GPU timestamp', 'LOD', '无头 Chrome', 'vsync']) {
      expect(all).toContain(k);
    }
    // H1：口径写清主对比指标是 cpu.median / load，frame 只作参考
    expect(all).toContain('主对比指标为 cpu.medianMs 与 load.ms');
    expect(all).toContain('--disable-frame-rate-limit --disable-gpu-vsync');
    // M6：两侧共同设定写成实测事实（引擎页显式关光照/置黑/关后处理）
    expect(all).toContain('CesiumGPU 页');
    expect(all).toContain('globe.enableLighting=false');
  });

  it('H1: compare-cesium launches Chrome with frame-rate-limit/vsync disabled in both arg lists', () => {
    const src = fs.readFileSync(path.join(REPO, 'scripts', 'bench', 'compare-cesium.mjs'), 'utf8');
    const launch = src.indexOf('export function launchBenchChrome');
    expect(launch).toBeGreaterThan(-1);
    const launchBody = src.slice(launch, src.indexOf('export async function removeDirRetry', launch));
    const cfg = src.indexOf('chromeArgs: [');
    expect(cfg).toBeGreaterThan(-1);
    const cfgLine = src.slice(cfg, src.indexOf('\n', cfg));
    for (const f of [
      '--disable-frame-rate-limit', '--disable-gpu-vsync',
      '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
    ]) {
      expect(launchBody).toContain(f);
      expect(cfgLine).toContain(f);
    }
  });

  it('L15: cesium-fetch writes marker.buildDir as full Build/Cesium (no prefix truncation)', () => {
    const src = fs.readFileSync(path.join(REPO, 'scripts', 'bench', 'cesium-fetch.mjs'), 'utf8');
    expect(src).not.toContain("buildRel.split('/').slice(1).join('/')");
    expect(src).toContain('buildDir: buildRel,');
  });
});

