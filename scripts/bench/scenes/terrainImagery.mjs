/**
 * terrainImagery.mjs - S5 `terrain-imagery` (optional scene): procedural DEM + offline single-image imagery.
 * Terrain: engine.SyntheticTerrainProvider({ heightFunction: engine.syntheticMountainDem, maximumLevel: 12 }).
 * Imagery: inline SingleTileProvider cropping /images/world.jpg into an XYZ pyramid (rewritten from 17_localImage.html).
 * Fidelity note: imagery is a single global image (fidelity downgrade vs multi-level streaming).
 * True-render gates: terrainLayer.stats.renderTiles > 0, failedTiles === 0, probe nonBgRatio/variance >= budget mins.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { withBenchSession, rel } from '../lib/session.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..', '..');
const PAGE = path.join(HERE, '..', 'pages', 'terrain-imagery.html');
const PAGE_URL = '/terrain-imagery.html';
const IMAGE = path.join(REPO, 'public', 'images', 'world.jpg');
// 斜视海岸山区固定机位：world.jpg 在 (114.3,30.5) 处是均匀深蓝、64px 探针窗在地表只有
// 0.4–1.9 km（远小于 14.5 km/纹素），必为纯色假阴性；改选 lon −107 / lat 25.0 墨西哥西海岸
// （跨纬度亮度 15↔229 的海岸对比带），斜视 100 km（pitch = −atan(7500/100000)）让中心
// 64×64 窗覆盖 66–163 km 地面段、全落在对比带内（真机探针 nonBg≈0.94 / variance≈813）。
const CAMERA = { lon: -107, lat: 24.1007, height: 7500, headingDeg: 0, pitchDeg: -4.29 };
const BENCH_WAIT_MS = 120000; // wait for page <script type=module> to define window.__bench
const CONFIG = { terrainLevel: 12, settleMs: 2000, image: '/images/world.jpg' };

function probeThresholds() {
  try {
    const budgets = JSON.parse(fs.readFileSync(path.join(REPO, 'scripts', 'bench', 'budgets.json'), 'utf8'));
    const sc = budgets.scenes && budgets.scenes['terrain-imagery'];
    return {
      nonBgRatioMin: Number(sc?.probes?.nonBgRatioMin ?? budgets.defaults?.probes?.nonBgRatioMin ?? 0.05),
      varianceMin: Number(sc?.probes?.varianceMin ?? budgets.defaults?.probes?.varianceMin ?? 100),
    };
  } catch (e) {
    return { nonBgRatioMin: 0.05, varianceMin: 100 };
  }
}

function engineUrl() {
  return '/@fs/' + REPO.replace(/\\/g, '/') + '/src/index.ts';
}

async function withTimeout(promise, ms, what) {
  let timer = null;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`wait ${what} timeout (${ms} ms)`)), ms); }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function buildPagePath(ctx) {
  const qs = new URLSearchParams({
    engineUrl: engineUrl(),
    warmup: String(ctx.warmup),
    frames: String(ctx.frames),
    terrainLevel: String(CONFIG.terrainLevel),
    settleMs: String(CONFIG.settleMs),
    image: CONFIG.image,
    cam: `${CAMERA.lon},${CAMERA.lat},${CAMERA.height},${CAMERA.headingDeg},${CAMERA.pitchDeg}`,
  });
  return `${PAGE_URL}?${qs}`;
}

function assembleDetails(outcome, cdpErrors) {
  const readyInfo = outcome.readyInfo || {};
  const meta = outcome.meta || {};
  const sample = outcome.sample || {};
  const probe = sample.probe && !sample.probe.error ? sample.probe : null;
  return {
    timingSource: meta.timingSource || sample.gpuSource || 'raf-fallback',
    gpuMs: sample.gpuMs !== undefined ? sample.gpuMs : null,
    cpuMs: sample.cpuMs || [],
    frameMs: sample.frameMs || [],
    load: {
      ms: Number.isFinite(readyInfo.loadMs) ? readyInfo.loadMs : null,
      readyCriterion: readyInfo.readyInfo && typeof readyInfo.readyInfo.criterion === 'string'
        ? readyInfo.readyInfo.criterion : '',
    },
    workload: sample.workload || {},
    probes: {
      nonBgRatio: probe ? probe.nonBgRatio : null,
      variance: probe ? probe.variance : null,
      means: probe ? probe.means : null,
      points: [],
      pageErrors: Array.isArray(sample.pageErrors) ? sample.pageErrors : [],
      cdpErrors: cdpErrors,
    },
    state: { ...(sample.state || {}), samplingWindow: sample.samplingWindow || null },
    memory: sample.memory || { jsHeapMB: null, vramEstimateMB: null, note: 'no sample' },
  };
}

function checkTrueRender(outcome, thresholds) {
  const sample = outcome.sample || {};
  const probe = sample.probe;
  if (!probe || probe.error) return `probe failed: ${(probe && probe.error) || 'no result'}`;
  const pageErrors = Array.isArray(sample.pageErrors) ? sample.pageErrors : [];
  if (pageErrors.length > 0) return `page errors ${pageErrors.length}: ${pageErrors[0]}`;
  const wl = sample.workload || {};
  const rt = wl.terrainTiles;
  if (!(typeof rt === 'number' && rt > 0)) return `terrain renderTiles=${JSON.stringify(rt)} (expected > 0)`;
  const im = wl.imageryProvider;
  if (!(im && typeof im.loaded === 'number' && im.loaded > 0 && im.failed === 0)) {
    return `imagery loaded=${JSON.stringify(im && im.loaded)} failed=${JSON.stringify(im && im.failed)} (expected loaded > 0, failed == 0)`;
  }
  if (typeof probe.nonBgRatio === 'number' && probe.nonBgRatio < thresholds.nonBgRatioMin) {
    return `probe nonBgRatio ${probe.nonBgRatio} < ${thresholds.nonBgRatioMin}`;
  }
  if (typeof probe.variance === 'number' && probe.variance < thresholds.varianceMin) {
    return `probe variance ${probe.variance} < ${thresholds.varianceMin}`;
  }
  return null;
}

/** Wait until the page registers its bench protocol (window.__bench with a .ready promise). */
/** Fetch the page's first __errors entries (empty string when the page is dead). */
async function pageErrorsHead(session) {
  try {
    const raw = await session.evaluate('JSON.stringify((window.__errors || []).slice(0, 3))');
    const errs = JSON.parse(raw);
    return Array.isArray(errs) && errs.length > 0 ? errs.join(' | ') : '';
  } catch (e) {
    return '';
  }
}
async function waitForBench(session, timeoutMs = BENCH_WAIT_MS) {
  const expr = "typeof window.__bench === 'object' && window.__bench !== null && typeof window.__bench.ready !== 'undefined'";
  try {
    await session.waitFor(timeoutMs, expr, 'bench protocol window.__bench');
  } catch (e) {
    let errs = [];
    try { errs = JSON.parse(await session.evaluate('JSON.stringify(window.__errors || [])')); } catch (e2) { errs = []; }
    const head = Array.isArray(errs) && errs.length > 0 ? errs.slice(0, 3).join(' | ') : '(no __errors captured)';
    throw new Error(String((e && e.message) || e) + '; page __errors: ' + head);
  }
}
/**
 * Bring the bench Chrome window to the foreground. Chrome pauses rAF for fully occluded windows,
 * which stalls frameHooks (probe); best-effort, failure is logged only.
 */
async function bringToFront(session, log) {
  try {
    await session.cdp.send('Page.bringToFront');
  } catch (e) {
    if (log) log(`Page.bringToFront failed: ${String((e && e.message) || e)}`);
  }
}
export default {
  name: 'terrain-imagery',
  async requires() {
    if (!fs.existsSync(PAGE)) return { ok: false, reason: `page missing ${rel(PAGE)}` };
    if (!fs.existsSync(IMAGE)) return { ok: false, reason: `image missing ${rel(IMAGE)}` };
    return { ok: true };
  },
  async run(ctx) {
    const pagePath = buildPagePath(ctx);
    const thresholds = probeThresholds();
    const out = await withBenchSession(ctx, { name: 'terrain-imagery', pagePath }, async (session) => {
      await waitForBench(session, BENCH_WAIT_MS);
      await bringToFront(session, ctx.log);
      const readyInfo = await withTimeout(session.evaluate('window.__bench.ready'), 220000, 'terrain page ready').catch(async (e) => { const h = await pageErrorsHead(session); throw new Error(String((e && e.message) || e) + (h ? '; page __errors: ' + h : '')); });
      const metaRaw = await session.evaluate('JSON.stringify({ timingSource: window.__bench.timingSource, gpuSupported: window.__bench.gpuSupported })');
      const meta = JSON.parse(metaRaw);
      const sample = await withTimeout(session.evaluate('window.__bench.sample()'), 300000, 'terrain sample()').catch(async (e) => { const h = await pageErrorsHead(session); throw new Error(String((e && e.message) || e) + (h ? '; page __errors: ' + h : '')); });
      const dbgRaw = await session.evaluate('JSON.stringify(typeof window.__debug === "function" ? window.__debug() : null)');
      return { readyInfo, meta, sample, debug: JSON.parse(dbgRaw) };
    });
    const cdpErrors = out.cdpErrors.slice();
    if (out.error) {
      return {
        ok: false,
        error: String((out.error && out.error.message) || out.error),
        details: { ...assembleDetails(out.result || {}, cdpErrors), cleanup: out.cleanup, cdpErrors },
      };
    }
    const outcome = out.result;
    const details = assembleDetails(outcome, cdpErrors);
    details.cleanup = out.cleanup;
    details.config = {
      ...CONFIG,
      terrain: 'SyntheticTerrainProvider(syntheticMountainDem)',
      imagery: 'SingleTileProvider(/images/world.jpg) - single-tile-cropped (fidelity downgrade: not multi-level tile streaming)',
      camera: CAMERA,
    };
    const failReason = cdpErrors.length > 0
      ? `CDP errors ${cdpErrors.length}: ${cdpErrors[0]}`
      : checkTrueRender(outcome, thresholds);
    if (failReason) {
      // run.mjs 失败路径不保留 details 的 workload/probes；把最小诊断拼进 error 便于单场排障。
      const diag = JSON.stringify({
        probe: outcome.sample && outcome.sample.probe,
        workload: outcome.sample && outcome.sample.workload,
        ready: outcome.readyInfo && outcome.readyInfo.readyInfo,
        debug: outcome.debug,
      });
      return { ok: false, error: failReason + ' | diag ' + diag.slice(0, 1600), details };
    }
    return { ok: true, error: null, details };
  },
};

