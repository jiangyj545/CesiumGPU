/**
 * splats1m.mjs - S4 `splats-1m`: 1M synthetic gaussians (PLY, deterministic) on one camera setup.
 * One page session measures up to six variants (details.variants -> rows splats-1m:full /
 * :fullOrbit / :lod / :budget200k / :lodOrbit / :budget200kOrbit):
 *   full             - SplatModel full 1M (LOD off), static camera (static shortcut active)
 *   fullOrbit        - SplatModel full 1M, camera orbits the view target with heading +0.5 deg/frame
 *                      (design S4 orbit variant: breaks SplatPass static-camera shortcut -> per-frame
 *                       projection/sort actually runs; independent of SplatLayer/LOD availability)
 *   lod              - SplatLayer.fromDataAsync, maxVisibleSplats=Infinity (cull only)
 *   budget200k       - SplatLayer.fromDataAsync, maxVisibleSplats=200000
 *   lodOrbit         - SplatLayer (cull only) + same orbit as fullOrbit: moving-camera LOD cost is
 *                      the correct comparison against fullOrbit (static lod vs full is ~identical)
 *   budget200kOrbit  - SplatLayer (maxVisibleSplats=200000) + same orbit as fullOrbit
 * LOD feature-detect: page checks typeof engine.SplatLayer?.fromDataAsync === 'function'.
 * Missing SplatLayer -> details.lod = { supported:false } and only `full` (+ `fullOrbit`) are measured; scene does not fail.
 * Budget probe: budget200k / budget200kOrbit visibleSplats must be > 0 and <= budget + tileTarget (first crossing tile kept).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { withBenchSession, FIXTURES_DIR, rel } from '../lib/session.mjs';
import { ensureSplatsFixture, splatsFixtureParams, DEFAULTS } from '../lib/fixtures.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..', '..');
const FIXTURE_BASE = path.dirname(FIXTURES_DIR); // <REPO>/.omc/tmp/bench
const PAGE = path.join(HERE, '..', 'pages', 'splats-1m.html');
const PAGE_URL = '/splats-1m.html';
const EXPECTED = { count: DEFAULTS.splatCount, budget200k: 200000, tileTarget: 65536 };
const ORBIT_MODES = new Set(['fullOrbit', 'lodOrbit', 'budget200kOrbit']);
const MODEL_MODES = new Set(['full', 'fullOrbit']);
const BUDGET_MODES = new Set(['budget200k', 'budget200kOrbit']);
const LAYER_MODES = ['lod', 'budget200k', 'lodOrbit', 'budget200kOrbit'];
const MODES = ['full', 'fullOrbit', 'lod', 'budget200k', 'lodOrbit', 'budget200kOrbit'];
// 站点原点（模型中心）固定；机位对准 tile-0007（南侧外围环块，count 93,798，含 (60,90) 处密集团块）：
// budget 200k 时引擎按「投影面积/高斯数」评分该块排第一、必被选中；正对场地中心时选中的是外侧两块、
// 中心探针全空（.omc/tmp/bench-smoke/sim-tiles.mjs 模拟）。lat/lon 由原点 + ENU 偏移 (east 60, north -136.8) 算出。
const SITE = { lon: 114.4057, lat: 30.507 };
const CAMERA = { lon: 114.406326, lat: 30.505771, height: 220, headingDeg: 0, pitchDeg: -78 };
const BENCH_WAIT_MS = 120000; // wait for page <script type=module> to define window.__bench

function probeThresholds() {
  try {
    const budgets = JSON.parse(fs.readFileSync(path.join(REPO, 'scripts', 'bench', 'budgets.json'), 'utf8'));
    const sc = budgets.scenes && budgets.scenes['splats-1m'];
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
    fixture: '/fixtures/splats-1m/splats-1m.ply',
    lon: String(SITE.lon),
    lat: String(SITE.lat),
    cam: `${CAMERA.lon},${CAMERA.lat},${CAMERA.height},${CAMERA.headingDeg},${CAMERA.pitchDeg}`,
  });
  return `${PAGE_URL}?${qs}`;
}
function assembleVariantDetails(sample, opts) {
  const timingSource = opts.timingSource || sample.gpuSource || 'raf-fallback';
  const probe = sample.probe && !sample.probe.error ? sample.probe : null;
  const details = {
    timingSource: timingSource,
    gpuMs: sample.gpuMs !== undefined ? sample.gpuMs : null,
    cpuMs: sample.cpuMs || [],
    frameMs: sample.frameMs || [],
  };
  details.load = {
    ms: Number.isFinite(opts.loadMs) ? opts.loadMs : null,
    readyCriterion: opts.readyCriterion || '',
  };
  details.workload = sample.workload || {};
  details.probes = {
    nonBgRatio: probe ? probe.nonBgRatio : null,
    variance: probe ? probe.variance : null,
    means: probe ? probe.means : null,
    points: [],
    pageErrors: Array.isArray(sample.pageErrors) ? sample.pageErrors : [],
    cdpErrors: opts.cdpErrors || [],
  };
  details.state = { ...(sample.state || {}), samplingWindow: sample.samplingWindow || null };
  details.memory = sample.memory || { jsHeapMB: null, vramEstimateMB: null, note: 'no sample' };
  return details;
}

function checkVariant(mode, sample, thresholds) {
  const probe = sample.probe;
  if (!probe || probe.error) return `${mode}: probe failed: ${(probe && probe.error) || 'no result'}`;
  const pageErrors = Array.isArray(sample.pageErrors) ? sample.pageErrors : [];
  if (pageErrors.length > 0) return `${mode}: page errors ${pageErrors.length}: ${pageErrors[0]}`;
  const wl = sample.workload || {};
  const vis = wl.visibleSplats;
  if (MODEL_MODES.has(mode) && wl.splats !== EXPECTED.count) {
    return `${mode}: splats=${JSON.stringify(wl.splats)} (expected ${EXPECTED.count})`;
  }
  if (!(typeof vis === 'number' && vis > 0)) return `${mode}: visibleSplats=${JSON.stringify(vis)} (expected > 0)`;
  if (BUDGET_MODES.has(mode)) {
    const cap = EXPECTED.budget200k + EXPECTED.tileTarget;
    if (vis > cap) return `${mode}: visibleSplats=${vis} > budget+tileTarget=${cap}`;
  }
  if (typeof probe.nonBgRatio === 'number' && probe.nonBgRatio < thresholds.nonBgRatioMin) {
    return `${mode}: probe nonBgRatio ${probe.nonBgRatio} < ${thresholds.nonBgRatioMin}`;
  }
  if (typeof probe.variance === 'number' && probe.variance < thresholds.varianceMin) {
    return `${mode}: probe variance ${probe.variance} < ${thresholds.varianceMin}`;
  }
  return null;
}

/** Wait until the page registers its bench protocol (window.__bench with a .ready promise). */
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
export default {
  name: 'splats-1m',
  async requires() {
    if (!fs.existsSync(PAGE)) return { ok: false, reason: `page missing ${rel(PAGE)}` };
    return { ok: true };
  },
  async run(ctx) {
    const force = !!(ctx.args && ctx.args.updateFixtures);
    const fixture = await ensureSplatsFixture({ runDir: FIXTURE_BASE, force, log: ctx.log });
    ctx.log(`fixture ${rel(fixture.dir)} (generated=${fixture.generated}, files=${fixture.fileCount})`);
    const pagePath = buildPagePath(ctx);
    const thresholds = probeThresholds();
    const out = await withBenchSession(ctx, { name: 'splats-1m', pagePath }, async (session) => {
      await waitForBench(session, BENCH_WAIT_MS);
      await bringToFront(session, ctx.log);
      const readyInfo = await withTimeout(session.evaluate('window.__bench.ready'), 200000, 'splats page ready').catch(async (e) => { const h = await pageErrorsHead(session); throw new Error(String((e && e.message) || e) + (h ? '; page __errors: ' + h : '')); });
      const metaRaw = await session.evaluate('JSON.stringify({ timingSource: window.__bench.timingSource, gpuSupported: window.__bench.gpuSupported, lodSupported: window.__bench.lodSupported === true })');
      const meta = JSON.parse(metaRaw);
      const modes = {};
      const samples = {};
      const modeErrors = {};
      const sampleFull = await withTimeout(session.evaluate('window.__bench.sample()'), 400000, 'splats sample(full)').catch(async (e) => { const h = await pageErrorsHead(session); throw new Error(String((e && e.message) || e) + (h ? '; page __errors: ' + h : '')); });
      samples.full = sampleFull;
      modes.full = { loadMs: readyInfo && readyInfo.loadMs, visibleSplats: sampleFull.workload && sampleFull.workload.visibleSplats };
      // M8 orbit variant (design S4): SplatModel full + heading +0.5 deg/frame; independent of LOD.
      await bringToFront(session, ctx.log);
      try {
        const sw = await withTimeout(session.evaluate(`window.__setMode('fullOrbit')`), 300000, 'setMode fullOrbit');
        const s = await withTimeout(session.evaluate('window.__bench.sample()'), 400000, 'splats sample(fullOrbit)');
        samples.fullOrbit = s;
        modes.fullOrbit = { loadMs: sw && sw.loadMs, visibleSplats: sw && sw.visibleSplats, passStats: sw && sw.passStats };
      } catch (e) {
        const h = await pageErrorsHead(session);
        modeErrors.fullOrbit = String((e && e.message) || e) + (h ? '; page __errors: ' + h : '');
      }
      if (meta.lodSupported) {
        await bringToFront(session, ctx.log);
        for (const mode of LAYER_MODES) {
          try {
            const sw = await withTimeout(session.evaluate(`window.__setMode(${JSON.stringify(mode)})`), 300000, 'setMode ' + mode);
            const s = await withTimeout(session.evaluate('window.__bench.sample()'), 400000, 'splats sample(' + mode + ')');
            samples[mode] = s;
            modes[mode] = { loadMs: sw && sw.loadMs, visibleSplats: sw && sw.visibleSplats, passStats: sw && sw.passStats };
          } catch (e) {
            const h = await pageErrorsHead(session);
            modeErrors[mode] = String((e && e.message) || e) + (h ? '; page __errors: ' + h : '');
          }
        }
      }
      return { readyInfo, meta, samples, modes, modeErrors };
    });
    return finishSplats(ctx, out, { fixture, thresholds });
  },
};

function finishSplats(ctx, out, { fixture, thresholds }) {
  const cdpErrors = out && Array.isArray(out.cdpErrors) ? out.cdpErrors.slice() : [];
  const result = (out && out.result) || {};
  const readyInfo = result.readyInfo || {};
  const meta = result.meta || {};
  const samples = result.samples || {};
  const modes = result.modes || {};
  const modeErrors = result.modeErrors || {};
  const lodSupported = meta.lodSupported === true;
  const cleanup = out && out.cleanup ? out.cleanup : null;
  const variants = {};
  const failures = [];
  for (const mode of MODES) {
    const sample = samples[mode];
    if (!sample) continue;
    const loadMs = mode === 'full' ? readyInfo.loadMs : (modes[mode] && modes[mode].loadMs);
    const criterion = mode === 'full'
      ? ((readyInfo.readyInfo && readyInfo.readyInfo.criterion) || 'SplatModel full ready + visibleSplats>0 for 10 frames')
      : `mode-switch: destroy + rebuild ${MODEL_MODES.has(mode) ? 'SplatModel' : 'SplatLayer'}` +
        `${ORBIT_MODES.has(mode) ? ' + orbit heading +0.5 deg/frame' : ''} + visibleSplats>0 for 10 frames`;
    const vd = assembleVariantDetails(sample, {
      timingSource: meta.timingSource || sample.gpuSource || 'raf-fallback',
      loadMs, readyCriterion: criterion, cdpErrors: cdpErrors,
    });
    vd.cleanup = cleanup;
    variants[mode] = vd;
    const reason = checkVariant(mode, sample, thresholds);
    if (reason) failures.push(reason);
  }
  const lodReason = lodSupported
    ? null
    : ((readyInfo.readyInfo && readyInfo.readyInfo.lodUnsupportedReason) || 'SplatLayer.fromDataAsync not exported from engine');
  const details = {
    variants,
    lod: {
      supported: lodSupported,
      reason: lodReason,
      featureDetect: "typeof engine.SplatLayer?.fromDataAsync === 'function'",
      modes: {
        full: {
          measured: !!samples.full,
          loadMs: Number.isFinite(readyInfo.loadMs) ? readyInfo.loadMs : null,
          visibleSplats: modes.full ? modes.full.visibleSplats : null,
        },
        lod: samples.lod
          ? { measured: true, loadMs: modes.lod && modes.lod.loadMs, visibleSplats: modes.lod && modes.lod.visibleSplats, passStats: modes.lod && modes.lod.passStats }
          : { measured: false, reason: modeErrors.lod || lodReason || 'not measured' },
        budget200k: samples.budget200k
          ? { measured: true, budget: EXPECTED.budget200k, tileTarget: EXPECTED.tileTarget, loadMs: modes.budget200k && modes.budget200k.loadMs, visibleSplats: modes.budget200k && modes.budget200k.visibleSplats, passStats: modes.budget200k && modes.budget200k.passStats }
          : { measured: false, reason: modeErrors.budget200k || lodReason || 'not measured' },
        lodOrbit: samples.lodOrbit
          ? { measured: true, loadMs: modes.lodOrbit && modes.lodOrbit.loadMs, visibleSplats: modes.lodOrbit && modes.lodOrbit.visibleSplats, passStats: modes.lodOrbit && modes.lodOrbit.passStats }
          : { measured: false, reason: modeErrors.lodOrbit || lodReason || 'not measured' },
        budget200kOrbit: samples.budget200kOrbit
          ? { measured: true, budget: EXPECTED.budget200k, tileTarget: EXPECTED.tileTarget, loadMs: modes.budget200kOrbit && modes.budget200kOrbit.loadMs, visibleSplats: modes.budget200kOrbit && modes.budget200kOrbit.visibleSplats, passStats: modes.budget200kOrbit && modes.budget200kOrbit.passStats }
          : { measured: false, reason: modeErrors.budget200kOrbit || lodReason || 'not measured' },
      },
    },
    fixture: {
      dir: rel(fixture.dir), generated: fixture.generated, fileCount: fixture.fileCount,
      totalBytes: fixture.totalBytes ?? null, params: splatsFixtureParams({}),
    },
    cleanup,
  };
  if (out && out.error) {
    return { ok: false, error: String((out.error && out.error.message) || out.error), details };
  }
  if (!variants.full) return { ok: false, error: 'splats-1m: full variant missing', details };
  for (const mode of MODES) {
    if (modeErrors[mode]) failures.unshift(`${mode}: ${modeErrors[mode]}`);
  }
  if (cdpErrors.length > 0) failures.unshift(`CDP errors ${cdpErrors.length}: ${cdpErrors[0]}`);
  if (failures.length > 0) {
    // run.mjs 失败路径不保留 details.workload/probes；把各变体最小诊断拼进 error 便于单场排障。
    const diag = {};
    for (const mode of MODES) {
      const s = samples[mode];
      if (s) diag[mode] = { probe: s.probe, workload: s.workload, pageErrors: s.pageErrors };
    }
    return { ok: false, error: failures[0] + ' | diag ' + JSON.stringify(diag).slice(0, 1800), details };
  }
  return { ok: true, error: null, details };
}
