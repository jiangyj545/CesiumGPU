/**
 * gltfModel.mjs - S2 `gltf-model`: 80 x CesiumMilkTruck.glb + 40 x groundvehicle.gltf = 120 instances.
 * Assets come from REPO/public (/data/...), served by the bench vite publicDir (REPO/public).
 * Layout mirrors the page LAYOUT constant: 10 cols x 12 rows, spacing 15 m (rows 0-7 trucks, 8-11 gv),
 * grid shifted by -spacing/2 so a truck sits at the site centre (centre 64x64 probe frames it).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { withBenchSession, rel } from '../lib/session.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..', '..');
const PAGE = path.join(HERE, '..', 'pages', 'gltf-model.html');
const PAGE_URL = '/gltf-model.html';
const SITE = { lon: 114.4057, lat: 30.507 };
const CAMERA = { lon: SITE.lon, lat: SITE.lat - 0.000173, height: 90, headingDeg: 0, pitchDeg: -78 };
const BENCH_WAIT_MS = 120000; // wait for page <script type=module> to define window.__bench
// Keep in sync with LAYOUT / TRUCK_URL / GV_URL in scripts/bench/pages/gltf-model.html
const EXPECTED = { models: 120, trucks: 80, groundVehicles: 40 };
const ASSETS = [
  path.join(REPO, 'public', 'data', 'model', 'CesiumMilkTruck', 'CesiumMilkTruck.glb'),
  path.join(REPO, 'public', 'data', 'gltf', 'groundvehicle.gltf'),
];

function probeThresholds() {
  try {
    const budgets = JSON.parse(fs.readFileSync(path.join(REPO, 'scripts', 'bench', 'budgets.json'), 'utf8'));
    const sc = budgets.scenes && budgets.scenes['gltf-model'];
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
    lon: String(SITE.lon),
    lat: String(SITE.lat),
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
  if (wl.models !== EXPECTED.models) return `models=${JSON.stringify(wl.models)} (expected ${EXPECTED.models})`;
  if (!(typeof wl.primitives === 'number' && wl.primitives > 0)) return `primitives=${JSON.stringify(wl.primitives)} (expected > 0)`;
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
 * which stalls frameHooks (probe) and waitStableVisible; best-effort, failure is logged only.
 */
async function bringToFront(session, log) {
  try {
    await session.cdp.send('Page.bringToFront');
  } catch (e) {
    if (log) log(`Page.bringToFront failed: ${String((e && e.message) || e)}`);
  }
}
export default {
  name: 'gltf-model',
  async requires() {
    if (!fs.existsSync(PAGE)) return { ok: false, reason: `page missing ${rel(PAGE)}` };
    for (const a of ASSETS) {
      if (!fs.existsSync(a)) return { ok: false, reason: `asset missing ${rel(a)}` };
    }
    return { ok: true };
  },
  async run(ctx) {
    const pagePath = buildPagePath(ctx);
    const thresholds = probeThresholds();
    const out = await withBenchSession(ctx, { name: 'gltf-model', pagePath }, async (session) => {
      await waitForBench(session, BENCH_WAIT_MS);
      await bringToFront(session, ctx.log);
      const readyInfo = await withTimeout(session.evaluate('window.__bench.ready'), 200000, 'gltf page ready').catch(async (e) => { const h = await pageErrorsHead(session); throw new Error(String((e && e.message) || e) + (h ? '; page __errors: ' + h : '')); });
      const metaRaw = await session.evaluate('JSON.stringify({ timingSource: window.__bench.timingSource, gpuSupported: window.__bench.gpuSupported })');
      const meta = JSON.parse(metaRaw);
      const sample = await withTimeout(session.evaluate('window.__bench.sample()'), 300000, 'gltf sample()').catch(async (e) => { const h = await pageErrorsHead(session); throw new Error(String((e && e.message) || e) + (h ? '; page __errors: ' + h : '')); });
      return { readyInfo, meta, sample };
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
    details.config = { ...EXPECTED, grid: '10x12 spacing 15 m (offset -7.5 m both axes)', clock: 'not advanced (deterministic static pose)' };
    const failReason = cdpErrors.length > 0
      ? `CDP errors ${cdpErrors.length}: ${cdpErrors[0]}`
      : checkTrueRender(outcome, thresholds);
    if (failReason) {
      // run.mjs 失败路径不保留 details 的 workload/probes；把最小诊断拼进 error 便于单场排障。
      const diag = JSON.stringify({
        probe: outcome.sample && outcome.sample.probe,
        workload: outcome.sample && outcome.sample.workload,
        ready: outcome.readyInfo && outcome.readyInfo.readyInfo,
      });
      return { ok: false, error: failReason + ' | diag ' + diag.slice(0, 600), details };
    }
    return { ok: true, error: null, details };
  },
};
