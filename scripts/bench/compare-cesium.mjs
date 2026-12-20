#!/usr/bin/env node
/**
 * compare-cesium.mjs — CesiumGPU vs CesiumJS 1.148.1 same-machine benchmark comparison.
 *
 * Orchestration: ensure cached CesiumJS build -> resolve fixtures -> start one
 * temporary vite (engine /@fs + static mounts /fixtures/ and /cesium-build/) ->
 * for each scenario, serially per side per repeat: fresh headless Chrome
 * (exclusive profile, 1280x720 dpr=1 via CDP), navigate, await __bench.ready,
 * run __bench.sample() -> aggregate -> compare.json + compare.md + stdout table.
 *
 * CLI: node scripts/bench/compare-cesium.mjs [--offline] [--frames N] [--warmup N]
 *        [--repeat N] [--scene cmp-city-tiles,cmp-points-1m] [--city-variant auto|b3dm|gltf]
 *        [--fixtures-dir DIR] [--out DIR] [--json] [--keep] [--help]
 * Exit codes: 0 = ran (both sides ok) OR skipped (offline, cache missing);
 *             1 = a side/scenario failed or cleanup not clean; 2 = usage/internal error.
 */
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { ensureCesiumCache, getCacheState, CESIUM_VERSION, CACHE_ROOT_REL } from './cesium-fetch.mjs';
import {
  REPO, sleep, rel, findFreePort, findBrowser, isExited, waitExited,
  closeBrowser, cleanupIsClean, Cdp, evaluate, waitFor, navTo, waitHttp,
} from '../e2e/harness.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT_FIXTURES_DIR = path.join(REPO, '.omc', 'tmp', 'bench', 'fixtures');
export const DEFAULT_OUT_ROOT = path.join(REPO, '.omc', 'tmp', 'bench-cesium-runs');
const VIEWPORT = { width: 1280, height: 720, dpr: 1 };

// ── Stats (pure; nearest-rank p95, even-length median = mean of middle two) ──
let statsImpl = null;

function cleanSamples(values) {
  if (!Array.isArray(values)) return [];
  return values.filter((v) => typeof v === 'number' && Number.isFinite(v)).sort((a, b) => a - b);
}

export function mean(values) {
  const s = cleanSamples(values);
  if (s.length === 0) return null;
  let sum = 0;
  for (const v of s) sum += v;
  return sum / s.length;
}

export function median(values) {
  const s = cleanSamples(values);
  if (s.length === 0) return null;
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

export function p95(values) {
  const s = cleanSamples(values);
  if (s.length === 0) return null;
  const rank = Math.ceil(0.95 * s.length); // nearest-rank (1-based)
  return s[Math.min(s.length - 1, Math.max(0, rank - 1))];
}

function round4(v) {
  return typeof v === 'number' && Number.isFinite(v) ? Math.round(v * 10000) / 10000 : null;
}

/** Summarize raw samples into {samples, meanMs, medianMs, p95Ms, minMs, maxMs}; null if empty. */
export function summarize(values) {
  const s = cleanSamples(values);
  if (s.length === 0) return null;
  const impl = statsImpl;
  const med = impl && typeof impl.median === 'function' ? impl.median(s) : median(s);
  const p = impl && typeof impl.p95 === 'function' ? impl.p95(s) : p95(s);
  const mn = impl && typeof impl.mean === 'function' ? impl.mean(s) : mean(s);
  return {
    samples: s.length,
    meanMs: round4(mn),
    medianMs: round4(med),
    p95Ms: round4(p),
    minMs: round4(s[0]),
    maxMs: round4(s[s.length - 1]),
  };
}

/** Prefer bench lib/stats.mjs when it exists and exports the same API (single source). */
export async function preferLibStats() {
  try {
    const mod = await import('./lib/stats.mjs');
    if (mod && typeof mod.median === 'function' && typeof mod.p95 === 'function') {
      statsImpl = mod;
      return 'lib/stats.mjs';
    }
  } catch (e) {
    if (!e || (e.code !== 'ERR_MODULE_NOT_FOUND' && e.code !== 'ENOENT')) {
      process.stderr.write(`[compare-cesium] lib/stats.mjs 加载失败，使用内置统计：${(e && e.message) || e}\n`);
    }
  }
  return 'builtin';
}

// ── Static mounts (vite pre-middleware; traversal-safe) ─────────────────────

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json',
  '.css': 'text/css; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
  '.bin': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.b3dm': 'application/octet-stream',
  '.pnts': 'application/octet-stream',
  '.ply': 'application/octet-stream',
  '.txt': 'text/plain; charset=utf-8',
};

/** Resolve relPath under rootDir; return null when it escapes (traversal guard). */
export function resolveSafePath(rootDir, relPath) {
  if (typeof rootDir !== 'string' || typeof relPath !== 'string') return null;
  if (rootDir.includes('\0') || relPath.includes('\0')) return null;
  const root = path.resolve(rootDir);
  const cleaned = relPath.replace(/^\/+/, '');
  const resolved = path.resolve(root, cleaned);
  if (resolved !== root && !resolved.startsWith(root + path.sep)) return null;
  return resolved;
}

/** Node http middleware serving `mounts` = [{prefix:'/fixtures/', root:absDir}]. */
export function createMountMiddleware(mounts) {
  const list = (mounts || []).map((m) => ({
    prefix: m.prefix.endsWith('/') ? m.prefix : m.prefix + '/',
    root: path.resolve(m.root),
  }));
  return function benchMountMiddleware(req, res, next) {
    const rawUrl = req.url || '/';
    const pathname = rawUrl.split('?')[0];
    let mount = null;
    for (const m of list) {
      if (pathname.startsWith(m.prefix)) { mount = m; break; }
    }
    if (!mount) { next(); return; }
    let decoded;
    try { decoded = decodeURIComponent(pathname); } catch { res.writeHead(400); res.end('bad request'); return; }
    if (!decoded.startsWith(mount.prefix)) { res.writeHead(403); res.end('forbidden'); return; }
    const file = resolveSafePath(mount.root, decoded.slice(mount.prefix.length));
    if (!file) { res.writeHead(403, { 'content-type': 'text/plain; charset=utf-8' }); res.end('forbidden'); return; }
    fs.stat(file, (err, st) => {
      if (err || !st.isFile()) { res.writeHead(404, { 'content-type': 'text/plain; charset=utf-8' }); res.end('not found'); return; }
      fs.readFile(file, (rerr, data) => {
        if (rerr) { res.writeHead(404); res.end('not found'); return; }
        res.writeHead(200, {
          'content-type': MIME[path.extname(file).toLowerCase()] || 'application/octet-stream',
          'content-length': data.length,
          'cache-control': 'no-store',
        });
        res.end(data);
      });
    });
  };
}

/** Vite plugin exposing the npm-static mounts (imported by generated vite.config.mjs). */
export function benchMountPlugin(mounts) {
  return {
    name: 'bench-static-mounts',
    configureServer(server) {
      server.middlewares.use(createMountMiddleware(mounts));
    },
  };
}

// ── Camera derivation from tileset.json root transform + boundingVolume.box ─

const WGS84_A = 6378137.0;
const WGS84_F = 1 / 298.257223563;
const WGS84_E2 = WGS84_F * (2 - WGS84_F);

export function ecefToGeodetic(x, y, z) {
  const lon = Math.atan2(y, x);
  const p = Math.hypot(x, y);
  let lat = Math.atan2(z, p * (1 - WGS84_E2));
  for (let i = 0; i < 10; i++) {
    const s = Math.sin(lat);
    const N = WGS84_A / Math.sqrt(1 - WGS84_E2 * s * s);
    lat = Math.atan2(z + WGS84_E2 * N * Math.sin(lat), p);
  }
  const s = Math.sin(lat);
  const N = WGS84_A / Math.sqrt(1 - WGS84_E2 * s * s);
  const h = Math.abs(Math.cos(lat)) > 1e-9 ? p / Math.cos(lat) - N : Math.abs(z) - N * (1 - WGS84_E2);
  return { lon: (lon * 180) / Math.PI, lat: (lat * 180) / Math.PI, height: h };
}

export function readRootBounds(tilesetJson) {
  const root = tilesetJson && tilesetJson.root;
  const box = root && root.boundingVolume && root.boundingVolume.box;
  if (!Array.isArray(box) || box.length < 12 || box.slice(0, 12).some((n) => !Number.isFinite(n))) return null;
  const local = [box[0], box[1], box[2]];
  const half = [
    Math.hypot(box[3], box[4], box[5]),
    Math.hypot(box[6], box[7], box[8]),
    Math.hypot(box[9], box[10], box[11]),
  ];
  const m = Array.isArray(root.transform) && root.transform.length === 16 ? root.transform : null;
  let ecef;
  if (m) {
    ecef = [
      m[0] * local[0] + m[4] * local[1] + m[8] * local[2] + m[12],
      m[1] * local[0] + m[5] * local[1] + m[9] * local[2] + m[13],
      m[2] * local[0] + m[6] * local[1] + m[10] * local[2] + m[14],
    ];
  } else {
    ecef = local;
  }
  return { centerEcef: ecef, centerLocal: local, halfExtents: half };
}

/**
 * Camera for both sides (identical lon/lat/height/heading/pitch).
 * - city: south of the root box center; pitch -35; height chosen so the whole
 *   box fits the 60deg-horizontal fov at 16:9 (margins below).
 * - points: straight down over the center; height fits the box in frame.
 */
export function computeCameraFromTileset(tilesetJson, opts = {}) {
  const mode = opts.mode || 'city';
  const bounds = readRootBounds(tilesetJson);
  if (!bounds) {
    return mode === 'points'
      ? { lon: 114.4057, lat: 30.507, height: 1200, headingDeg: 0, pitchDeg: -89.5 }
      : { lon: 114.422, lat: 30.525, height: 4500, headingDeg: 0, pitchDeg: -35 };
  }
  const g = ecefToGeodetic(bounds.centerEcef[0], bounds.centerEcef[1], bounds.centerEcef[2]);
  if (mode === 'points') {
    const tanH = Math.tan(Math.PI / 6); // fov 60deg on larger edge (horizontal at 16:9)
    const tanV = tanH * (VIEWPORT.height / VIEWPORT.width);
    const hx = bounds.halfExtents[0];
    const hy = bounds.halfExtents[1];
    const h = 1.1 * Math.max((2 * hx) / (2 * tanH), (2 * hy) / (2 * tanV));
    return {
      lon: round4(g.lon), lat: round4(g.lat), height: Math.max(50, round4(h)),
      headingDeg: 0, pitchDeg: opts.pitchDeg ?? -89.5,
    };
  }
  const pitchDeg = opts.pitchDeg ?? -35;
  const pitch = (pitchDeg * Math.PI) / 180;
  const tanH = Math.tan(Math.PI / 6);
  const tanV = tanH * (VIEWPORT.height / VIEWPORT.width);
  const halfFov = Math.atan(tanV);
  const topTan = Math.tan(Math.abs(pitch) - halfFov);
  const bottomTan = Math.tan(Math.abs(pitch) + halfFov);
  const groundOffsetPerH = 1 / Math.tan(Math.abs(pitch));
  const southMarginPerH = groundOffsetPerH - 1 / bottomTan;
  const northMarginPerH = 1 / topTan - groundOffsetPerH;
  const hx = bounds.halfExtents[0];
  const hy = bounds.halfExtents[1];
  const hReq = Math.max(hy / southMarginPerH, hy / northMarginPerH, hx / tanH);
  const h = opts.height ?? Math.max(4500, 1.08 * hReq);
  const metersPerDegLat = 110900;
  const camLat = g.lat - (groundOffsetPerH * h) / metersPerDegLat;
  return {
    lon: round4(g.lon), lat: round4(camLat), height: round4(h),
    headingDeg: 0, pitchDeg: pitchDeg,
  };
}

export function formatCam(cam) {
  return [cam.lon, cam.lat, cam.height, cam.headingDeg, cam.pitchDeg].join(',');
}

// ── CLI args / skip decision ────────────────────────────────────────────────

export const SCENARIO_NAMES = ['cmp-city-tiles', 'cmp-points-1m'];

function parsePositiveInt(raw, flag) {
  const n = Number(raw);
  if (!Number.isInteger(n) || n <= 0) throw new Error(`${flag} 需要正整数，得到 ${JSON.stringify(raw)}`);
  return n;
}

export function parseArgs(argv) {
  const o = {
    offline: false, frames: 300, warmup: null, repeat: 1, json: false, keep: false, help: false,
    out: null, scenes: [...SCENARIO_NAMES], cityVariant: 'auto', fixturesDir: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`参数 ${a} 缺少取值`);
      return argv[++i];
    };
    if (a === '--offline') o.offline = true;
    else if (a === '--json') o.json = true;
    else if (a === '--keep') o.keep = true;
    else if (a === '--help' || a === '-h') o.help = true;
    else if (a === '--frames') o.frames = parsePositiveInt(next(), a);
    else if (a === '--warmup') o.warmup = parsePositiveInt(next(), a);
    else if (a === '--repeat') o.repeat = parsePositiveInt(next(), a);
    else if (a === '--out') o.out = next();
    else if (a === '--scene' || a === '--only') o.scenes = next().split(',').map((s) => s.trim()).filter(Boolean);
    else if (a === '--city-variant') o.cityVariant = next();
    else if (a === '--fixtures-dir') o.fixturesDir = next();
    else throw new Error(`未知参数：${a}`);
  }
  for (const s of o.scenes) {
    if (!SCENARIO_NAMES.includes(s)) throw new Error(`未知场景：${s}（可选：${SCENARIO_NAMES.join(' / ')}）`);
  }
  if (!['auto', 'b3dm', 'gltf'].includes(o.cityVariant)) throw new Error('--city-variant 只能是 auto | b3dm | gltf');
  return o;
}

/** Pure skip decision: offline + cache not valid -> skip with identifiable reason. */
export function decideSkip({ offline, cacheState }) {
  if (cacheState && cacheState.status === 'valid') return { skip: false, reason: null };
  if (offline) return { skip: true, reason: 'cesium-cache-missing' };
  return { skip: false, reason: null };
}

// ── Scenarios / fixtures ────────────────────────────────────────────────────

export const SCENARIOS = {
  'cmp-city-tiles': {
    kind: 'city',
    enginePage: '/pages/cesium/cmp-city-tiles-engine.html',
    cesiumPage: '/pages/cesium/cmp-city-tiles-cesium.html',
    warmup: 240,
  },
  'cmp-points-1m': {
    kind: 'points',
    enginePage: '/pages/cesium/cmp-points-1m-engine.html',
    cesiumPage: '/pages/cesium/cmp-points-1m-cesium.html',
    warmup: 120,
  },
};

export function resolveFixture(scenarioName, fixturesDir, cityVariant = 'auto') {
  const sc = SCENARIOS[scenarioName];
  if (!sc) return null;
  let candidates;
  if (scenarioName === 'cmp-city-tiles') {
    if (cityVariant === 'b3dm') candidates = ['city-b3dm'];
    else if (cityVariant === 'gltf') candidates = ['city-gltf'];
    else candidates = ['city-b3dm', 'city-gltf'];
  } else {
    candidates = ['points-1m'];
  }
  for (const dirName of candidates) {
    const dir = path.join(fixturesDir, dirName);
    const tilesetPath = path.join(dir, 'tileset.json');
    if (fs.existsSync(tilesetPath)) {
      return {
        dir, dirName, tilesetPath,
        urlPath: `/fixtures/${dirName}/tileset.json`,
        variant: dirName === 'city-gltf' ? 'gltf' : dirName === 'city-b3dm' ? 'b3dm' : null,
      };
    }
  }
  return null;
}

function readJsonIfExists(file) {
  try {
    if (!fs.existsSync(file)) return null;
    return JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch (e) {
    return { error: String((e && e.message) || e) };
  }
}

function stampOf(ms) {
  const d = new Date(ms);
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

// ── Browser / vite helpers (bench-thin shell over harness primitives) ───────

export function launchBenchChrome(port, profileDir, browser) {
  const proc = spawn(browser, [
    '--headless=new',
    // 与 scripts/bench/lib/session.mjs 的 benchChromeArgs 同款：解除帧率上限 / 垂直同步 / 后台节流，
    // rAF 尽量贴真实耗时出帧（无头合成器节拍仍可能限制 frame；主对比指标是 cpu.median/load，frame 只作参考）。
    '--disable-frame-rate-limit',
    '--disable-gpu-vsync',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    '--enable-unsafe-webgpu',
    '--no-sandbox',
    '--disable-gpu-sandbox',
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${profileDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--force-device-scale-factor=1',
    `--window-size=${VIEWPORT.width},${VIEWPORT.height}`,
    'about:blank',
  ], { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let stderr = '';
  proc.stderr.on('data', (d) => { stderr += d; });
  proc.on('exit', () => { proc.__exited = true; });
  proc.getStderr = () => stderr;
  return proc;
}

export async function removeDirRetry(dir, tries = 30, waitMs = 500) {
  let lastError = null;
  for (let i = 0; i < tries; i++) {
    try {
      fs.rmSync(dir, { recursive: true, force: true });
      return { removed: true, lastError: null };
    } catch (e) {
      lastError = String((e && e.message) || e);
      await sleep(waitMs);
    }
  }
  return { removed: false, lastError };
}

const SLASH = (p) => String(p).replace(/\\/g, '/');

export function buildViteConfigSource({ pagesRoot, mounts, repoRoot }) {
  const meUrl = pathToFileURL(fileURLToPath(import.meta.url)).href;
  return `import { defineConfig } from 'vite';
import { benchMountPlugin } from ${JSON.stringify(meUrl)};

export default defineConfig({
  root: ${JSON.stringify(SLASH(pagesRoot))},
  appType: 'mpa',
  logLevel: 'warn',
  resolve: {
    alias: { draco3dgltf: ${JSON.stringify(SLASH(path.join(repoRoot, 'node_modules', 'draco3dgltf')))} },
  },
  optimizeDeps: { noDiscovery: true, include: ['draco3dgltf/draco_decoder_gltf_nodejs.js'] },
  server: {
    host: '127.0.0.1',
    strictPort: true,
    // 关 HMR：对比页不接受热更新/整页 reload（Vite 默认会注入 /@vite/client，
    // 运行期间 scripts/bench 下任何文件变动都会触发 full-reload 打断采样）。
    hmr: false,
    fs: { strict: false },
    watch: { ignored: ['**/profile-*/**'] },
  },
  plugins: [
    {
      name: 'bench-wgsl-loader',
      transform(src, id) {
        if (id.split('?')[0].endsWith('.wgsl')) return { code: 'export default ' + JSON.stringify(src) + ';', map: null };
        return undefined;
      },
    },
    benchMountPlugin(${JSON.stringify(mounts)}),
  ],
});
`;
}

function startCompareVite(port, cfgPath, repoRoot) {
  const proc = spawn(
    process.execPath,
    [path.join(repoRoot, 'node_modules', 'vite', 'bin', 'vite.js'),
      '--config', cfgPath, '--port', String(port), '--strictPort', '--host', '127.0.0.1'],
    { cwd: repoRoot, env: { ...process.env, BROWSER: 'none' }, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true },
  );
  let text = '';
  proc.stdout.on('data', (d) => { text += d; });
  proc.stderr.on('data', (d) => { text += d; });
  proc.on('exit', () => { proc.__exited = true; });
  proc.getLog = () => text;
  return proc;
}

async function stopVite(vite) {
  if (!vite) return { viteExited: true, killErrors: [] };
  const killErrors = [];
  try {
    if (!isExited(vite)) await waitExited(vite, 3000);
  } catch (e) {
    killErrors.push('waitExited: ' + String((e && e.message) || e));
  }
  if (!isExited(vite)) {
    try { vite.kill('SIGTERM'); } catch (e) { if (e && e.code !== 'ESRCH') killErrors.push('kill SIGTERM: ' + e.message); }
    try { await waitExited(vite, 5000); } catch (e) { killErrors.push('waitExited2: ' + String((e && e.message) || e)); }
  }
  if (!isExited(vite)) {
    try { spawnSync('taskkill', ['/pid', String(vite.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true, timeout: 15000 }); } catch (e) { killErrors.push('taskkill: ' + String((e && e.message) || e)); }
    try { await waitExited(vite, 5000); } catch (e) { killErrors.push('waitExited3: ' + String((e && e.message) || e)); }
  }
  return { viteExited: isExited(vite), killErrors };
}

// ── One side / one repeat (fresh Chrome, exclusive profile) ─────────────────

export function buildSideResult({ readyInfo, sample, pageErrors, cdpErrors }) {
  const s = sample || {};
  return {
    loadMs: readyInfo && typeof readyInfo.loadMs === 'number' ? round4(readyInfo.loadMs) : null,
    readyInfo: readyInfo && readyInfo.readyInfo ? readyInfo.readyInfo : null,
    metrics: {
      frame: summarize(s.frameMs),
      cpu: summarize(s.cpuMs),
      gpu: summarize(s.gpuMs),
    },
    metricSources: {
      frame: 'rAF 时间戳间隔（独立 rAF 循环）',
      cpu: s.cpuSource || null,
      gpu: s.gpuSource || null,
    },
    workload: s.workload || null,
    probes: s.probes || null,
    // samplingWindow（真渲染帧 / rAF 帧数 / 兜底标记）并入 state：与 scripts/bench/scenes/*.mjs 同口径，CAVEATS 指向它
    state: (s.state || s.samplingWindow) ? { ...(s.state || {}), samplingWindow: s.samplingWindow || null } : null,
    pageErrors: Array.isArray(pageErrors) ? pageErrors : (s.pageErrors || []),
    cdpErrors: Array.isArray(cdpErrors) ? cdpErrors : [],
  };
}

/**
 * 等页面 __bench.ready，同时每 pollMs 轮询一次 window.__benchDebug（引擎/页面自己的
 * stats 时间线 + errors）并写日志：ready 的黑盒等待一旦超时或 target 关闭，仍能拿到
 * 最后现场。返回 { readyInfo, diagPolls }；失败时抛出的错误消息附最后现场。
 */
async function awaitReadyWithDiagnostics(cdp, { timeoutMs = 125000, pollMs = 5000, label = 'page', log = () => {} } = {}) {
  const t0 = Date.now();
  const readyP = evaluate(cdp, 'window.__bench.ready');
  readyP.catch(() => { /* 由下方 race 分支消费，避免未处理拒绝 */ });
  const diagPolls = [];
  const dbgExpr = 'window.__benchDebug == null ? null : JSON.stringify(window.__benchDebug)';
  for (;;) {
    let timer = null;
    const tickP = new Promise((resolve) => { timer = setTimeout(() => resolve({ type: 'tick' }), pollMs); });
    const raced = await Promise.race([
      readyP.then((value) => ({ type: 'ready', value }), (error) => ({ type: 'error', error })),
      tickP,
    ]);
    clearTimeout(timer);
    if (raced.type === 'ready') return { readyInfo: raced.value, diagPolls };
    if (raced.type === 'error') {
      const msg = String((raced.error && raced.error.message) || raced.error);
      const last = diagPolls.length ? diagPolls[diagPolls.length - 1].snap : null;
      throw new Error(msg + (msg.includes('lastStats=') ? '' : `（最后诊断：${last ?? 'null'}）`));
    }
    if (Date.now() - t0 >= timeoutMs) {
      const last = diagPolls.length ? diagPolls[diagPolls.length - 1].snap : null;
      throw new Error(`等 __bench.ready 超时（${timeoutMs} ms）；最后诊断：${last ?? 'null'}`);
    }
    const snap = await evaluate(cdp, dbgExpr).catch((e) => `eval-error: ${String((e && e.message) || e)}`);
    const entry = { tMs: Date.now() - t0, snap };
    diagPolls.push(entry);
    log(`[compare-cesium] ${label} diag t=${Math.round(entry.tMs / 1000)}s ${String(snap).slice(0, 600)}`);
  }
}

async function runSideOnce({ browser, workDir, label, url, navTimeoutMs = 30000, log = () => {} }) {
  const profileDir = path.join(workDir, 'profile-' + label);
  fs.mkdirSync(profileDir, { recursive: true });
  const debugPort = await findFreePort(9300 + (process.pid % 500));
  const cdpErrors = [];
  const navEvents = [];
  const t0 = Date.now();
  let chrome = null;
  let cdp = null;
  let out = null;
  let error = null;
  let diagPolls = [];
  try {
    chrome = launchBenchChrome(debugPort, profileDir, browser);
    await waitHttp(`http://127.0.0.1:${debugPort}/json/version`, 40000, 'Chrome 远程调试端口');
    const listRes = await waitHttp(`http://127.0.0.1:${debugPort}/json/list`, 10000, 'Chrome 页面列表');
    const targets = Array.isArray(listRes.json) ? listRes.json : [];
    const page = targets.find((t) => t && t.type === 'page' && t.webSocketDebuggerUrl);
    if (!page) throw new Error('Chrome 没有可用的 page 目标');
    cdp = await Cdp.connect(page.webSocketDebuggerUrl);
    cdp.on('Runtime.exceptionThrown', (p) => {
      const d = (p && p.exceptionDetails) || {};
      const desc = (d.exception && (d.exception.description || d.exception.className)) || d.text || '';
      cdpErrors.push(String(desc).slice(0, 600));
    });
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    cdp.on('Page.frameNavigated', (p) => {
      const f = (p && p.frame) || {};
      navEvents.push({ tMs: Date.now() - t0, event: 'frameNavigated', url: String(f.url || '').slice(0, 300) });
    });
    cdp.on('Inspector.targetCrashed', () => {
      navEvents.push({ tMs: Date.now() - t0, event: 'targetCrashed' });
    });
    await cdp.send('Inspector.enable').catch(() => { /* 可选：拿不到崩溃事件不影响主流程 */ });
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: VIEWPORT.width, height: VIEWPORT.height, deviceScaleFactor: VIEWPORT.dpr, mobile: false,
    });
    await navTo(cdp, url);
    await waitFor(cdp, navTimeoutMs, 'window.__bench && typeof window.__bench.sample === "function"', '对比页 __bench 协议');
    const ready = await awaitReadyWithDiagnostics(cdp, { label, log });
    diagPolls = ready.diagPolls;
    const readyInfo = ready.readyInfo;
    const sample = await evaluate(cdp, 'window.__bench.sample()');
    const pageErrors = await evaluate(cdp, 'Array.isArray(window.__errors) ? window.__errors.slice() : []');
    out = buildSideResult({ readyInfo, sample, pageErrors, cdpErrors });
  } catch (e) {
    error = String((e && e.message) || e);
    if (navEvents.length) error += `；navEvents=${JSON.stringify(navEvents.slice(-6))}`;
  }
  const closed = await closeBrowser(cdp, chrome, profileDir, browser).catch((e) => ({
    chromeExited: false, chromeProcessesRemaining: null, processScanSkipped: false,
    killErrors: ['closeBrowser: ' + String((e && e.message) || e)],
  }));
  if (cdp && !cdp.closed) {
    try { cdp.ws.close(); } catch (e) { cdpErrors.push('ws.close: ' + String((e && e.message) || e)); }
  }
  // Keep failed profile dirs on disk for repro; remove on success.
  let profileRemoved = false;
  let profileError = null;
  if (!error) {
    const rm = await removeDirRetry(profileDir);
    profileRemoved = rm.removed;
    profileError = rm.lastError;
  }
  const cleanup = {
    chromeExited: closed.chromeExited === true,
    chromeProcessesRemaining: closed.chromeProcessesRemaining,
    processScanSkipped: closed.processScanSkipped === true,
    viteExited: true,
    profileRemoved,
    killErrors: [...(closed.killErrors || [])],
  };
  if (profileError) cleanup.killErrors.push(`profile 删除失败：${profileError}`);
  const clean = cleanupIsClean(cleanup);
  const pageErrs = out ? out.pageErrors : [];
  const failReason = error
    || (!out ? '无采样结果' : null)
    || (pageErrs.length ? 'pageErrors: ' + pageErrs[0] : null)
    || (cdpErrors.length ? 'cdpErrors: ' + cdpErrors[0] : null)
    || (!clean ? '清理不干净' : null);
  const ok = !failReason;
  return {
    label,
    ok,
    error: ok ? null : String(failReason),
    ...(out || { pageErrors: [], cdpErrors: cdpErrors.slice(), metrics: { frame: null, cpu: null, gpu: null }, metricSources: null, workload: null, probes: null, state: null, loadMs: null, readyInfo: null }),
    cdpErrors: out ? out.cdpErrors : cdpErrors.slice(),
    cleanup,
    wallMs: Date.now() - t0,
    diagPolls,
    navEvents,
    chromeStderrTail: ok ? null : String(chrome && chrome.getStderr ? chrome.getStderr() : '').slice(-1500),
  };
}

// ── Aggregation / comparison rows / markdown ────────────────────────────────

export function aggregateSide(repeatResults) {
  const list = Array.isArray(repeatResults) ? repeatResults : [];
  const okResults = list.filter((r) => r && r.ok);
  const bad = list.filter((r) => !r || !r.ok);
  const last = okResults[okResults.length - 1] || null;
  const pickAcross = (fn) => {
    const vals = okResults.map(fn).filter((v) => typeof v === 'number' && Number.isFinite(v));
    if (vals.length === 0) return null;
    return {
      medianMs: round4(median(vals)),
      minMs: round4(Math.min(...vals)),
      maxMs: round4(Math.max(...vals)),
      values: vals.map(round4),
    };
  };
  return {
    ok: list.length > 0 && bad.length === 0,
    error: bad.length ? (bad[0].error || 'failed') : null,
    repeats: list.length,
    metrics: {
      frame: {
        median: pickAcross((r) => r.metrics && r.metrics.frame && r.metrics.frame.medianMs),
        p95: pickAcross((r) => r.metrics && r.metrics.frame && r.metrics.frame.p95Ms),
        samples: last && last.metrics && last.metrics.frame ? last.metrics.frame.samples : 0,
      },
      cpu: {
        median: pickAcross((r) => r.metrics && r.metrics.cpu && r.metrics.cpu.medianMs),
        p95: pickAcross((r) => r.metrics && r.metrics.cpu && r.metrics.cpu.p95Ms),
      },
      gpu: {
        median: pickAcross((r) => r.metrics && r.metrics.gpu && r.metrics.gpu.medianMs),
        samples: last && last.metrics && last.metrics.gpu ? last.metrics.gpu.samples : 0,
      },
    },
    load: pickAcross((r) => r.loadMs),
    readyInfo: last ? last.readyInfo : null,
    sources: last ? last.metricSources : null,
    workload: last ? last.workload : null,
    probes: last ? last.probes : null,
    state: last ? last.state : null,
    pageErrors: last ? last.pageErrors : [],
    cdpErrors: last ? last.cdpErrors : [],
    cleanup: last ? last.cleanup : null,
    repeatDetails: list.map((r) => (r ? {
      label: r.label, ok: r.ok, error: r.error,
      loadMs: r.loadMs,
      frameMedianMs: r.metrics && r.metrics.frame ? r.metrics.frame.medianMs : null,
      frameP95Ms: r.metrics && r.metrics.frame ? r.metrics.frame.p95Ms : null,
      cpuMedianMs: r.metrics && r.metrics.cpu ? r.metrics.cpu.medianMs : null,
      gpuMedianMs: r.metrics && r.metrics.gpu ? r.metrics.gpu.medianMs : null,
      wallMs: r.wallMs,
    } : null)),
  };
}

export function buildCompareRows(sides) {
  const eng = sides && sides.cesiumgpu;
  const ces = sides && sides.cesiumjs;
  const em = (eng && eng.metrics) || {};
  const cm = (ces && ces.metrics) || {};
  const rows = [];
  const add = (metric, eAgg, cAgg, note) => {
    const ev = eAgg ? eAgg.medianMs : null;
    const cv = cAgg ? cAgg.medianMs : null;
    rows.push({
      metric,
      cesiumgpuMs: ev === null || ev === undefined ? null : round4(ev),
      cesiumjsMs: cv === null || cv === undefined ? null : round4(cv),
      ratioGpuOverJs: ev !== null && ev !== undefined && cv !== null && cv !== undefined && cv !== 0 ? round4(ev / cv) : null,
      cesiumgpuRangeMs: eAgg ? [eAgg.minMs, eAgg.maxMs] : null,
      cesiumjsRangeMs: cAgg ? [cAgg.minMs, cAgg.maxMs] : null,
      note,
    });
  };
  add('frame.medianMs', em.frame && em.frame.median, cm.frame && cm.frame.median, '参考指标（rAF 帧间隔中位；无头 Chrome 下可能被合成节拍钳制）');
  add('frame.p95Ms', em.frame && em.frame.p95, cm.frame && cm.frame.p95, 'rAF 帧间隔 p95（nearest-rank）');
  add('cpu.medianMs', em.cpu && em.cpu.median, cm.cpu && cm.cpu.median, '主对比指标（主线程单帧引擎耗时中位）');
  add('cpu.p95Ms', em.cpu && em.cpu.p95, cm.cpu && cm.cpu.p95, '主线程单帧引擎耗时 p95');
  add('load.ms', eng && eng.load, ces && ces.load, '主对比指标（导航→ready 耗时中位）');
  return rows;
}

function workloadCell(v) {
  if (v === null || v === undefined) return 'n/a';
  if (typeof v === 'number') return String(round4(v));
  return JSON.stringify(v);
}

export function buildWorkloadTable(sides) {
  const e = (sides && sides.cesiumgpu && sides.cesiumgpu.workload) || {};
  const c = (sides && sides.cesiumjs && sides.cesiumjs.workload) || {};
  const cs = c.statistics && typeof c.statistics === 'object' ? c.statistics : null;
  return [
    { field: 'drawn/visible tiles', engine: workloadCell(e.drawnTiles), cesium: workloadCell(c.visibleTiles) },
    { field: 'selected tiles', engine: workloadCell(e.selectedTiles), cesium: cs && typeof cs.selected === 'number' ? String(cs.selected) : 'n/a（非公开 API）' },
    { field: 'triangles', engine: workloadCell(e.triangles), cesium: workloadCell(c.triangles) },
    { field: 'points', engine: workloadCell(e.points), cesium: workloadCell(c.points) },
    { field: 'batches', engine: workloadCell(e.batches), cesium: 'n/a' },
    { field: 'tilesLoaded', engine: workloadCell(e.tilesetStats ? e.tilesetStats.drawn : null), cesium: workloadCell(c.tilesLoaded) },
    { field: 'raw statistics', engine: workloadCell(e.tilesetStats), cesium: workloadCell(c.statistics) },
  ];
}

export function buildProbeTable(sides) {
  const e = sides && sides.cesiumgpu ? sides.cesiumgpu.probes : null;
  const c = sides && sides.cesiumjs ? sides.cesiumjs.probes : null;
  const cell = (p, fn) => {
    if (!p) return 'n/a';
    if (p.error) return 'error: ' + p.error;
    const v = fn(p);
    if (v === undefined || v === null) return 'n/a';
    return typeof v === 'number' ? (Number.isFinite(v) ? v.toFixed(4) : 'NaN') : String(v);
  };
  const means = (p) => (Array.isArray(p.means) ? p.means.map((x) => Number(x).toFixed(1)).join(',') : 'n/a');
  return [
    { field: 'nonBgRatio', engine: cell(e, (p) => p.nonBgRatio), cesium: cell(c, (p) => p.nonBgRatio) },
    { field: 'variance', engine: cell(e, (p) => p.variance), cesium: cell(c, (p) => p.variance) },
    { field: 'means(r,g,b)', engine: cell(e, means), cesium: cell(c, means) },
    { field: 'source', engine: cell(e, (p) => (p.region && p.region.source) || 'n/a'), cesium: cell(c, (p) => (p.region && p.region.source) || 'n/a') },
  ];
}

export const CAVEATS = [
  'WebGPU（CesiumGPU，延迟 G-Buffer）vs WebGL2（CesiumJS，前向渲染）：管线架构不同，帧时不可直接归因。',
  'GPU timestamp 只有 CesiumGPU 侧可测（对比页已开 ViewerOptions.gpuTiming，适配器支持 timestamp-query 时从 scene.gpuFrameSamples 取中位数；无节流下 GPU 回读延迟导致部分帧无样本（256 槽环形缓冲），样本数见报告 N=），不进入对比表、只在报告里单列；CesiumJS 没有同款公开的 GPU 计时 API（gpu:null，不可比）。',
  '两侧共同设定：无影像、无地形（椭球面）、关天空盒/大气/雾/太阳/月亮、关后处理（FXAA/bloom/godRays）、关 TAA 与阴影、禁相机输入；视口 1280×720 dpr=1。实测设置：CesiumJS 页显式设 skyBox/skyAtmosphere/fog/sun/moon/showGroundAtmosphere/postProcessStages.fxaa 全关、globe.enableLighting=false、globe.baseColor=黑；CesiumGPU 页无天空/大气/雾/太阳/月亮 pass 可关，显式设 globe.enableLighting=false、globe.baseColor=黑、postProcess.enabled=false、shadow.enabled=false、taa.enabled=false。两侧均保留默认方向光照明 3D Tiles 内容（CesiumJS 默认太阳光 scene.light；引擎 Scene 默认 DirectionalLight intensity=1.2），仅地表椭球无光照置黑。',
  'cpu.medianMs 定义：CesiumGPU = Scene.render() 同步耗时（页面包裹）；CesiumJS = scene.preRender→scene.postRender 事件间耗时——口径近似而非恒等。performance.now() 在非跨源隔离页面分辨率为 0.1 ms，CesiumGPU 单帧同步耗时贴近该量化下限（0.1–0.3 ms 量级）时首位小数即噪声量级。',
  'frame.medianMs 两侧同法：独立 rAF 时间戳间隔；Chrome 以 --disable-frame-rate-limit --disable-gpu-vsync --disable-background-timer-throttling --disable-renderer-backgrounding --disable-backgrounding-occluded-windows 启动，但无头 Chrome 下 rAF 仍可能被合成器节拍或同机并发负载钳制——因此主对比指标为 cpu.medianMs 与 load.ms，frame 只作参考（repeat>1 时取各次中位的中位并给范围）。',
  'cmp-points-1m 点尺寸映射近似：引擎 pointSizePx=2 为固定 quad 半径（4×4 设备像素）；CesiumJS pointCloudShading.attenuation=false 使用其默认点尺寸——填充率不可直接比。',
  '引擎侧 GPU 背压感知帧门控（ViewerOptions.gpuBackpressureGating，缺省开启）：无节流下 GPU 在途帧达上限时该 rAF 不重绘、改把上一帧保持帧拷回交换链——GPU-bound 场景（points-1m）的 cpuMs / frameMs 因此不含交换链等待，且被门控的 rAF 数见结果 state.gpuGatedFrames（**Viewer 启动以来的累计值**，含 ready / 预热阶段，不能与采样窗 rAF 帧数相减；窗内实际渲染帧数看 state.samplingWindow.renderedFrames / rafFrames）；引擎对比页的采样窗按真渲染帧计（state.samplingWindow 记 renderedFrames / rafFrames / capped / warmupCapped），frameMs 仍是期间每个 rAF 的间隔。CesiumJS 侧无等价机制，GPU-bound 时其 rAF 会被交换链阻塞。帧间隔 / CPU p95 列须按此口径读，两侧渲染帧率不可直接用 frame.medianMs 反推。',
  '同资产同机位、各引擎自有 LOD 选择：CesiumJS 可见瓦片/选中瓦片数非公开 API；若两侧 workload 表里三角数/点数差 >20%，须先看 workload 再解读帧时。',
  'load.ms 含各自库加载与解码路径差异（CesiumJS 的 pnts 解码可能走 Worker，CesiumGPU 解码在主线程），属真实差异但受缓存与 JIT 抖动影响。',
  '单次实测仅代表当前环境（CPU/GPU/驱动/Chrome 版本/同机负载）；结论只陈述本次实测，禁止无口径的「快 X 倍」。',
];

function cellFor(v, range) {
  if (v === null || v === undefined) return 'n/a';
  const base = Number(v).toFixed(2);
  if (Array.isArray(range) && range.length === 2 && range[0] !== range[1]) {
    return `${base} (${Number(range[0]).toFixed(2)}–${Number(range[1]).toFixed(2)})`;
  }
  return base;
}

export function buildCompareMarkdown(compare) {
  const c = compare || {};
  const L = [];
  L.push('# CesiumGPU vs CesiumJS 同机性能对比');
  L.push('');
  L.push(`- runId：${c.runId || 'n/a'}`);
  L.push(`- 开始时间：${c.startedAt || 'n/a'}${c.durationMs != null ? `（耗时 ${(c.durationMs / 1000).toFixed(1)} s）` : ''}`);
  if (c.git) L.push(`- git：${c.git.commit || 'n/a'}${c.git.dirty ? '（有未提交改动）' : ''}`);
  if (c.env) {
    L.push(`- 环境：Node ${c.env.node || 'n/a'} / ${c.env.platform || 'n/a'} / CPU ${c.env.cpuModel || 'n/a'} × ${c.env.cpuCores || 'n/a'}`);
  }
  if (c.cesium) L.push(`- CesiumJS：${c.cesium.version}（来源 ${c.cesium.source || 'n/a'}，integrity ${c.cesium.integrity || 'n/a'}）`);
  if (c.config) {
    L.push(`- 口径：warmup 缺省按场景，采样 ${c.config.sampleFrames} 帧（引擎侧按真渲染帧计窗：WARMUP rAF 后再等 max(60, WARMUP/4) 次 Scene.render，采样等 ${c.config.sampleFrames} 次 Scene.render；CesiumJS 侧无门控，按 rAF 帧计，详见 docs/perf/README.md 4.1），repeat=${c.config.repeat}，视口 ${c.config.viewport.width}×${c.config.viewport.height} dpr=${c.config.viewport.dpr}，无头 Chrome`);
    L.push('- 主对比指标：cpu.medianMs 与 load.ms；frame.* 在无头 Chrome 下可能被刷新节拍钳制，仅作参考');
  }
  if (c.skipped) {
    L.push('');
    L.push(`> **跳过**：${c.skipReason}（未执行对比；离线且本地无 CesiumJS 缓存）`);
  }
  L.push('');
  for (const sc of c.scenarios || []) {
    L.push(`## 场景 ${sc.name}`);
    L.push('');
    if (sc.fixture) {
      L.push(`- 夹具：\`${sc.fixture.tileset}\`（variant=${sc.fixture.variant || 'n/a'}，${sc.fixture.dir}）`);
    }
    if (sc.camera) {
      L.push(`- 相机（两侧相同）：lon=${sc.camera.lon} lat=${sc.camera.lat} height=${sc.camera.height} m heading=${sc.camera.headingDeg}° pitch=${sc.camera.pitchDeg}°`);
    }
    if (sc.warmupFrames != null) L.push(`- 预热帧：${sc.warmupFrames}`);
    if (sc.ok !== undefined) L.push(`- 状态：${sc.ok ? 'BOTH OK' : 'FAILED'}${sc.error ? ' — ' + sc.error : ''}`);
    L.push('');
    if (Array.isArray(sc.rows) && sc.rows.length) {
      const ver = (c.cesium && c.cesium.version) || '';
      L.push(`| 指标 | CesiumGPU (WebGPU) | CesiumJS ${ver} (WebGL2) | 比值 GPU/JS | 备注 |`);
      L.push('|---|---|---|---|---|');
      for (const r of sc.rows) {
        const ratio = r.ratioGpuOverJs === null || r.ratioGpuOverJs === undefined ? 'n/a' : r.ratioGpuOverJs.toFixed(3);
        L.push(`| ${r.metric} | ${cellFor(r.cesiumgpuMs, r.cesiumgpuRangeMs)} | ${cellFor(r.cesiumjsMs, r.cesiumjsRangeMs)} | ${ratio} | ${r.note || ''} |`);
      }
      L.push('');
    }
    if (sc.gpuNote) {
      const ev = sc.gpuNote.engine && sc.gpuNote.engine.medianMs != null ? `${sc.gpuNote.engine.medianMs.toFixed(2)} ms` : '未启用/不可用';
      const evN = typeof sc.gpuNote.samples === 'number' && sc.gpuNote.samples > 0 ? `（N=${sc.gpuNote.samples}）` : '';
      L.push(`> GPU 时间戳：CesiumGPU=${ev}${evN}；${sc.gpuNote.note}`);
      L.push('');
    }
    if (Array.isArray(sc.workloadTable) && sc.workloadTable.length) {
      L.push('| workload | CesiumGPU | CesiumJS |');
      L.push('|---|---|---|');
      for (const w of sc.workloadTable) L.push(`| ${w.field} | ${w.engine} | ${w.cesium} |`);
      L.push('');
    }
    if (Array.isArray(sc.probeTable) && sc.probeTable.length) {
      L.push('| 像素探针（中心 64×64） | CesiumGPU | CesiumJS |');
      L.push('|---|---|---|');
      for (const w of sc.probeTable) L.push(`| ${w.field} | ${w.engine} | ${w.cesium} |`);
      L.push('');
    }
    if (Array.isArray(sc.notes) && sc.notes.length) {
      for (const n of sc.notes) L.push(`- 注：${n}`);
      L.push('');
    }
  }
  if (Array.isArray(c.caveats) && c.caveats.length) {
    L.push('## 口径与局限');
    L.push('');
    c.caveats.forEach((t, i) => L.push(`${i + 1}. ${t}`));
    L.push('');
  }
  if (c.check) {
    L.push('## 校验');
    L.push('');
    L.push(`- ok=${c.check.ok}${c.check.skipped ? '（skipped）' : ''}`);
    for (const f of c.check.failures || []) L.push(`- FAIL: ${f}`);
    for (const w of c.check.warnings || []) L.push(`- WARN: ${w}`);
    L.push('');
  }
  return L.join('\n');
}

// ── Scenario run / compare assembly ─────────────────────────────────────────

function gitInfo() {
  const run = (args) => {
    const r = spawnSync('git', args, { cwd: REPO, encoding: 'utf8', timeout: 15000 });
    if (r.error) return { ok: false, error: String(r.error.message || r.error) };
    return { ok: true, out: String(r.stdout || '') };
  };
  const head = run(['rev-parse', 'HEAD']);
  const st = run(['status', '--porcelain']);
  return {
    commit: head.ok ? (head.out.trim() || null) : null,
    dirty: st.ok ? st.out.trim().length > 0 : null,
  };
}

function envInfo() {
  const cpus = os.cpus();
  return {
    node: process.version,
    platform: `${process.platform} ${os.release()}`,
    cpuModel: cpus.length ? cpus[0].model : null,
    cpuCores: cpus.length,
    totalMemMb: Math.round(os.totalmem() / (1024 * 1024)),
  };
}

async function runScenarioWithFixture({ scenarioName, fixture, options, baseUrl, browser, workDir, log }) {
  const sc = SCENARIOS[scenarioName];
  let tilesetJson;
  try {
    tilesetJson = JSON.parse(fs.readFileSync(fixture.tilesetPath, 'utf8'));
  } catch (e) {
    throw new Error(`夹具 tileset.json 解析失败（${fixture.tilesetPath}）：${String((e && e.message) || e)}`);
  }
  const cam = computeCameraFromTileset(tilesetJson, { mode: sc.kind });
  const camStr = formatCam(cam);
  const warmup = options.warmup ?? sc.warmup;
  const engineUrl = '/@fs/' + SLASH(REPO) + '/src/index.ts';
  const qs = (obj) => Object.entries(obj).map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`).join('&');
  const common = { fixture: fixture.urlPath, cam: camStr, warmup, frames: options.frames, scene: sc.kind };
  const urls = {
    cesiumgpu: `${baseUrl}${sc.enginePage}?${qs({ ...common, engineUrl })}`,
    cesiumjs: `${baseUrl}${sc.cesiumPage}?${qs(common)}`,
  };
  const repeatResults = { cesiumgpu: [], cesiumjs: [] };
  for (let r = 1; r <= options.repeat; r++) {
    for (const side of ['cesiumgpu', 'cesiumjs']) {
      const label = `${scenarioName}-${side}-r${r}`;
      log(`[compare-cesium] ${label} …`);
      const res = await runSideOnce({ browser, workDir, label, url: urls[side], log });
      res.repeat = r;
      repeatResults[side].push(res);
      const fm = res.metrics && res.metrics.frame ? res.metrics.frame.medianMs : null;
      const cm = res.metrics && res.metrics.cpu ? res.metrics.cpu.medianMs : null;
      log(`[compare-cesium] ${label} ${res.ok ? 'ok' : 'FAIL'} frame.median=${fm ?? 'n/a'} cpu.median=${cm ?? 'n/a'} load=${res.loadMs ?? 'n/a'}${res.ok ? '' : ' err=' + res.error}`);
      if (!res.ok) {
        try {
          const dir = path.join(workDir, 'side-logs');
          fs.mkdirSync(dir, { recursive: true });
          fs.writeFileSync(path.join(dir, `${label}.log`), JSON.stringify({
            label, error: res.error, pageErrors: res.pageErrors, cdpErrors: res.cdpErrors,
            diagPolls: res.diagPolls || [], navEvents: res.navEvents || [],
            chromeStderrTail: res.chromeStderrTail, cleanup: res.cleanup,
          }, null, 2) + '\n');
        } catch (e) {
          log(`[compare-cesium] side log 写入失败：${String((e && e.message) || e)}`);
        }
      }
    }
  }
  const sides = {
    cesiumgpu: aggregateSide(repeatResults.cesiumgpu),
    cesiumjs: aggregateSide(repeatResults.cesiumjs),
  };
  const rows = buildCompareRows(sides);
  const notes = [];
  if (fixture.dirName === 'city-gltf') notes.push('使用 city-gltf（3D Tiles 1.1 glb 内容）夹具');
  return {
    name: scenarioName,
    ok: sides.cesiumgpu.ok && sides.cesiumjs.ok,
    error: [
      !sides.cesiumgpu.ok ? `cesiumgpu: ${sides.cesiumgpu.error}` : null,
      !sides.cesiumjs.ok ? `cesiumjs: ${sides.cesiumjs.error}` : null,
    ].filter(Boolean).join('; ') || null,
    fixture: {
      dir: rel(fixture.dir),
      tileset: fixture.urlPath,
      variant: fixture.variant,
      manifest: readJsonIfExists(path.join(fixture.dir, 'manifest.json')),
    },
    camera: cam,
    warmupFrames: warmup,
    sampleFrames: options.frames,
    pages: { cesiumgpu: sc.enginePage, cesiumjs: sc.cesiumPage },
    urls,
    sides,
    rows,
    gpuNote: {
      engine: sides.cesiumgpu.metrics.gpu.median,
      samples: sides.cesiumgpu.metrics.gpu.samples,
      cesium: null,
      note: 'GPU timestamp 只有 CesiumGPU 侧可测（引擎对比页启用 ViewerOptions.gpuTiming，支持 timestamp-query 时取 scene.gpuFrameSamples 中位数；无节流下 GPU 回读延迟导致部分帧无样本（256 槽环形缓冲），N 见左）；CesiumJS 无可比的公开 GPU 计时 API（不可比）；不在对比表里',
    },
    workloadTable: buildWorkloadTable(sides),
    probeTable: buildProbeTable(sides),
    notes,
  };
}

function writeCompareOutputs({ runDir, result, json, log }) {
  const jsonPath = path.join(runDir, 'compare.json');
  const mdPath = path.join(runDir, 'compare.md');
  const md = buildCompareMarkdown(result);
  try {
    fs.writeFileSync(jsonPath, JSON.stringify(result, null, 2) + '\n');
    fs.writeFileSync(mdPath, md);
  } catch (e) {
    log(`[compare-cesium] 输出写入失败：${String((e && e.message) || e)}`);
  }
  if (json) {
    process.stdout.write(JSON.stringify(result, null, 2) + '\n');
  } else {
    log('');
    log(md);
    log(`[compare-cesium] 输出：${rel(jsonPath)} / ${rel(mdPath)}`);
  }
}

export async function runCompare(options) {
  const log = options.json
    ? (m) => process.stderr.write(m + '\n')
    : (m) => process.stdout.write(m + '\n');
  const startedAt = Date.now();
  const runId = stampOf(startedAt);
  const runDir = options.out ? path.resolve(options.out) : path.join(DEFAULT_OUT_ROOT, runId);
  fs.mkdirSync(runDir, { recursive: true });
  const statsSource = await preferLibStats();
  const cacheRoot = path.join(REPO, CACHE_ROOT_REL);
  const cacheState = getCacheState(cacheRoot, CESIUM_VERSION);
  const skip = decideSkip({ offline: options.offline, cacheState });
  const base = {
    schemaVersion: 1,
    runId,
    startedAt: new Date(startedAt).toISOString(),
    git: gitInfo(),
    env: envInfo(),
    statsSource,
  };
  if (skip.skip) {
    const result = {
      ...base,
      durationMs: Date.now() - startedAt,
      skipped: true,
      skipReason: skip.reason,
      cesium: { version: CESIUM_VERSION, cacheDir: rel(cacheRoot), source: null, integrity: null, tarball: null },
      scenarios: [],
      caveats: CAVEATS,
      check: {
        ok: true, skipped: true, failures: [],
        warnings: [`跳过：${skip.reason}（--offline 且本地缓存无效/缺失；联网运行一次 node scripts/bench/compare-cesium.mjs 可拉取并填充缓存）`],
      },
    };
    writeCompareOutputs({ runDir, result, json: options.json, log });
    return { exitCode: 0, result };
  }
  const cache = ensureCesiumCache({
    offline: options.offline,
    cacheRoot,
    log: options.json ? (m) => process.stderr.write(m + '\n') : log,
  });
  if (!cache.ok) {
    const result = {
      ...base,
      durationMs: Date.now() - startedAt,
      skipped: false,
      cesium: {
        version: CESIUM_VERSION, cacheDir: rel(cacheRoot),
        source: cache.source || null, integrity: cache.integrity || null, tarball: cache.tarball || null,
      },
      error: cache.error || 'cesium fetch failed',
      scenarios: [],
      caveats: CAVEATS,
      check: { ok: false, skipped: false, failures: [`cesium 获取失败：${cache.error || 'unknown'}`], warnings: [] },
    };
    writeCompareOutputs({ runDir, result, json: options.json, log });
    return { exitCode: 1, result };
  }
  const fixturesDir = options.fixturesDir ? path.resolve(options.fixturesDir) : DEFAULT_FIXTURES_DIR;
  const earlyFailures = [];
  for (const name of options.scenes) {
    if (!resolveFixture(name, fixturesDir, options.cityVariant)) {
      earlyFailures.push(`夹具缺失：${name}（期望 ${rel(fixturesDir)}/<fixture>/tileset.json；先生成基准夹具再运行）`);
    }
  }
  if (earlyFailures.length) {
    const result = {
      ...base,
      durationMs: Date.now() - startedAt,
      skipped: false,
      cesium: {
        version: CESIUM_VERSION, cacheDir: rel(cacheRoot),
        source: cache.source, integrity: cache.integrity, tarball: cache.tarball, buildDir: rel(cache.buildDir),
      },
      config: {
        warmupFrames: options.warmup ?? null, sampleFrames: options.frames, repeat: options.repeat,
        viewport: VIEWPORT, fixturesDir: rel(fixturesDir), cityVariant: options.cityVariant,
      },
      scenarios: [],
      caveats: CAVEATS,
      check: { ok: false, skipped: false, failures: earlyFailures, warnings: [] },
    };
    writeCompareOutputs({ runDir, result, json: options.json, log });
    return { exitCode: 1, result };
  }
  const port = await findFreePort(5260 + (process.pid % 100) * 3);
  const mounts = [
    { prefix: '/fixtures/', root: fixturesDir },
    { prefix: '/cesium-build/', root: cache.buildDir },
  ];
  const pagesRoot = path.join(REPO, 'scripts', 'bench');
  const cfgPath = path.join(runDir, 'vite.config.mjs');
  fs.writeFileSync(cfgPath, buildViteConfigSource({ pagesRoot, mounts, repoRoot: REPO }));
  const vite = startCompareVite(port, cfgPath, REPO);
  const baseUrl = `http://127.0.0.1:${port}`;
  let browser = null;
  const scenarios = [];
  const failures = [];
  const warnings = [];
  try {
    await waitHttp(`${baseUrl}${SCENARIOS[options.scenes[0]].cesiumPage}`, 60000, 'compare vite 服务');
    browser = findBrowser();
    if (!browser) throw new Error('未找到 Chrome/Edge（可用 E2E_BROWSER 指定可执行路径）');
    for (const name of options.scenes) {
      let fixture = resolveFixture(name, fixturesDir, options.cityVariant);
      if (!fixture) { failures.push(`夹具缺失：${name}`); continue; }
      let out = null;
      try {
        out = await runScenarioWithFixture({ scenarioName: name, fixture, options, baseUrl, browser, workDir: runDir, log });
      } catch (e) {
        const msg = String((e && e.message) || e);
        failures.push(`${name}: ${msg}`);
        scenarios.push({ name, ok: false, error: msg, fixture: { dir: rel(fixture.dir), tileset: fixture.urlPath, variant: fixture.variant } });
        continue;
      }
      if (name === 'cmp-city-tiles' && options.cityVariant === 'auto' && fixture.variant === 'b3dm' && !out.sides.cesiumjs.ok) {
        const gltfFixture = resolveFixture('cmp-city-tiles', fixturesDir, 'gltf');
        if (gltfFixture) {
          log(`[compare-cesium] b3dm 的 CesiumJS 侧失败（${out.sides.cesiumjs.error}），回退 city-gltf 重跑场景 …`);
          try {
            const retry = await runScenarioWithFixture({ scenarioName: name, fixture: gltfFixture, options, baseUrl, browser, workDir: runDir, log });
            retry.notes.push(`b3dm 回退 city-gltf（原错误：${out.sides.cesiumjs.error}）`);
            out = retry;
          } catch (e) {
            out.notes.push(`city-b3dm 失败且 city-gltf 回退也失败：${String((e && e.message) || e)}`);
          }
        }
      }
      scenarios.push(out);
      if (!out.ok) failures.push(`${name}: ${out.error || 'failed'}`);
    }
  } catch (e) {
    failures.push(`编排异常：${String((e && e.message) || e)}`);
  } finally {
    const stop = await stopVite(vite);
    try {
      fs.writeFileSync(path.join(runDir, 'vite.log'), String(vite && vite.getLog ? vite.getLog() : ''));
    } catch (e) {
      warnings.push(`vite.log 写入失败：${String((e && e.message) || e)}`);
    }
    if (!stop.viteExited || stop.killErrors.length) {
      failures.push(`vite 清理不干净：exited=${stop.viteExited} errors=${stop.killErrors.join(' | ')}`);
    }
  }
  const compare = {
    ...base,
    durationMs: Date.now() - startedAt,
    skipped: false,
    cesium: {
      version: CESIUM_VERSION,
      source: cache.source,
      integrity: cache.integrity,
      tarball: cache.tarball,
      cacheDir: rel(cacheRoot),
      buildDir: rel(cache.buildDir),
    },
    config: {
      warmupFrames: options.warmup ?? null,
      sampleFrames: options.frames,
      repeat: options.repeat,
      viewport: VIEWPORT,
      browserPath: browser,
      chromeArgs: ['--headless=new', '--disable-frame-rate-limit', '--disable-gpu-vsync', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', '--enable-unsafe-webgpu', '--force-device-scale-factor=1', `--window-size=${VIEWPORT.width},${VIEWPORT.height}`],
      engineUrl: '/@fs/' + SLASH(REPO) + '/src/index.ts',
      fixturesDir: rel(fixturesDir),
      cityVariant: options.cityVariant,
    },
    scenarios,
    caveats: CAVEATS,
    check: { ok: failures.length === 0, skipped: false, failures, warnings },
  };
  writeCompareOutputs({ runDir, result: compare, json: options.json, log });
  return { exitCode: failures.length === 0 ? 0 : 1, result: compare };
}

// ── CLI ─────────────────────────────────────────────────────────────────────

const USAGE = [
  `比对 CesiumGPU (WebGPU) 与 CesiumJS ${CESIUM_VERSION} (WebGL2) 在同机同资产同机位下的帧时间。`,
  '',
  '用法：node scripts/bench/compare-cesium.mjs [选项]',
  '',
  '选项：',
  '  --offline            只用本地缓存（.omc/tmp/bench-cesium/）；缺失时写出 skipped JSON 且退出码 0',
  '  --frames N           采样帧数（默认 300）',
  '  --warmup N           预热帧数（默认按场景：city 240 / points 120）',
  '  --repeat N           每侧重复次数（默认 1；串行，每轮独立浏览器）',
  '  --scene A,B          只跑指定场景（cmp-city-tiles / cmp-points-1m）',
  '  --city-variant V     auto | b3dm | gltf（默认 auto：优先 city-b3dm，CesiumJS 侧失败时回退 city-gltf）',
  '  --fixtures-dir DIR   夹具目录（默认 .omc/tmp/bench/fixtures）',
  '  --out DIR            输出目录（默认 .omc/tmp/bench-cesium-runs/<runId>）',
  '  --json               仅向 stdout 输出对比 JSON（过程日志走 stderr）',
  '  --keep               保留运行目录与失败现场（成功时 profile 目录仍会清理）',
  '  --help, -h           显示本帮助',
  '',
  '退出码：0 成功或跳过（offline+无缓存）；1 某侧失败/清理不干净；2 用法或内部异常',
].join('\n');

export async function main(argv = process.argv.slice(2)) {
  let options;
  try {
    options = parseArgs(argv);
  } catch (e) {
    process.stderr.write(`[compare-cesium] 参数错误：${String((e && e.message) || e)}\n${USAGE}\n`);
    return 2;
  }
  if (options.help) {
    process.stdout.write(USAGE + '\n');
    return 0;
  }
  try {
    const { exitCode } = await runCompare(options);
    return exitCode;
  } catch (e) {
    process.stderr.write(`[compare-cesium] 内部异常：${String((e && e.stack) || e)}\n`);
    return 2;
  }
}

function isMainModule() {
  try {
    const entry = process.argv[1];
    if (!entry) return false;
    return path.resolve(entry) === fileURLToPath(import.meta.url);
  } catch (e) {
    return false;
  }
}

if (isMainModule()) {
  main().then((code) => { process.exitCode = code; }).catch((e) => {
    process.stderr.write(`[compare-cesium] fatal: ${String((e && e.stack) || e)}\n`);
    process.exitCode = 2;
  });
}

