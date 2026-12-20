/**
 * cityTiles.mjs — S1 `city-tiles`：3D Tiles 城市（b3dm，scale 2 = 160 瓦片 / 5120 栋）。
 * run 流程：夹具（manifest 缓存，--update-fixtures 强制重建；同步确保 city-gltf 供 compare auto 回退）
 * → withBenchSession → 页面 ready → sample() → 组装 details（gpuMs/cpuMs/frameMs/load/workload/probes/state/memory）。
 * 真渲染判据：tilesetStats.drawn>0、probe 无 error、pageErrors/cdpErrors 空、probe 非背景占比达标。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { withBenchSession, FIXTURES_DIR, rel } from '../lib/session.mjs';
import { ensureCityFixture, cityFixtureParams } from '../lib/fixtures.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..', '..');
const FIXTURE_BASE = path.dirname(FIXTURES_DIR); // <REPO>/.omc/tmp/bench（ensure* 落 <base>/fixtures/<name>）
const PAGE = path.join(HERE, '..', 'pages', 'city-tiles.html');
const CITY_SCRIPT = path.join(REPO, 'scripts', 'buildSampleCityTileset.mjs');
const PAGE_URL = '/city-tiles.html';
const EXPECTED = { scale: 2 };
const CAMERA = { lon: 114.4057, lat: 30.507, height: 6000, headingDeg: 0, pitchDeg: -40 };
const BENCH_WAIT_MS = 120000; // wait for page <script type=module> to define window.__bench
const CAMERA_NOTE = '斜俯视覆盖全城；机位写死保证确定性';

/** budgets.json 的探针阈值（单一事实来源，场景侧真渲染判据与预算层同源）。 */
function probeThresholds() {
  try {
    const budgets = JSON.parse(fs.readFileSync(path.join(REPO, 'scripts', 'bench', 'budgets.json'), 'utf8'));
    const sc = budgets.scenes && budgets.scenes['city-tiles'];
    return {
      nonBgRatioMin: Number(sc?.probes?.nonBgRatioMin ?? budgets.defaults?.probes?.nonBgRatioMin ?? 0.05),
      varianceMin: Number(sc?.probes?.varianceMin ?? budgets.defaults?.probes?.varianceMin ?? 100),
      minValidSamples: Number(sc?.minValidSamples ?? budgets.defaults?.minValidSamples ?? 60),
    };
  } catch (e) {
    return { nonBgRatioMin: 0.05, varianceMin: 100, minValidSamples: 60 };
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
      new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`等 ${what} 超时（${ms} ms）`)), ms); }),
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
    fixture: '/fixtures/city-b3dm/tileset.json',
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
  if (!probe || probe.error) return `探针失败：${(probe && probe.error) || '无结果'}`;
  const pageErrors = Array.isArray(sample.pageErrors) ? sample.pageErrors : [];
  if (pageErrors.length > 0) return `页面错误 ${pageErrors.length} 条：${pageErrors[0]}`;
  const drawn = sample.workload && sample.workload.drawnTiles;
  if (!(typeof drawn === 'number' && drawn > 0)) return `真渲染判据失败：drawnTiles=${JSON.stringify(drawn)}`;
  if (typeof probe.nonBgRatio === 'number' && probe.nonBgRatio < thresholds.nonBgRatioMin) {
    return `探针非背景占比 ${probe.nonBgRatio} < ${thresholds.nonBgRatioMin}`;
  }
  if (typeof probe.variance === 'number' && probe.variance < thresholds.varianceMin) {
    return `探针亮度方差 ${probe.variance} < ${thresholds.varianceMin}`;
  }
  return null;
}

/** Wait until the page registers its bench protocol (window.__bench with a .ready promise). */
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
  name: 'city-tiles',
  async requires() {
    if (!fs.existsSync(PAGE)) return { ok: false, reason: `页面缺失 ${rel(PAGE)}` };
    if (!fs.existsSync(CITY_SCRIPT)) return { ok: false, reason: `城市生成脚本缺失 ${rel(CITY_SCRIPT)}` };
    return { ok: true };
  },
  async run(ctx) {
    const force = !!(ctx.args && ctx.args.updateFixtures);
    const fixture = await ensureCityFixture({
      runDir: FIXTURE_BASE, scale: EXPECTED.scale, format: 'b3dm', force, log: ctx.log,
    });
    ctx.log(`夹具 ${rel(fixture.dir)}（generated=${fixture.generated}, files=${fixture.fileCount}）`);
    // M10: city-gltf（3D Tiles 1.1 glb content）供 compare-cesium 的 auto 回退使用（city-b3dm 缺失时
    // 回退 <REPO>/.omc/tmp/bench/fixtures/city-gltf）。run.mjs 的 --update-fixtures 只跑场景链，
    // 不会单独生成 gltf 版 → 在 city-tiles 场景链里同步确保（缓存命中只校验 manifest）。
    const gltfFixture = await ensureCityFixture({
      runDir: FIXTURE_BASE, scale: EXPECTED.scale, format: 'gltf', force, log: ctx.log,
    });
    ctx.log(`gltf 回退夹具 ${rel(gltfFixture.dir)}（generated=${gltfFixture.generated}, files=${gltfFixture.fileCount}）`);
    const pagePath = buildPagePath(ctx);
    const thresholds = probeThresholds();
    const out = await withBenchSession(ctx, { name: 'city-tiles', pagePath }, async (session) => {
      await waitForBench(session, BENCH_WAIT_MS);
      const readyInfo = await withTimeout(session.evaluate('window.__bench.ready'), 180000, 'city 页面 ready');
      const metaRaw = await session.evaluate('JSON.stringify({ timingSource: window.__bench.timingSource, gpuSupported: window.__bench.gpuSupported })');
      const meta = JSON.parse(metaRaw);
      const sample = await withTimeout(session.evaluate('window.__bench.sample()'), 300000, 'city sample()');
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
    details.fixture = { dir: rel(fixture.dir), generated: fixture.generated, fileCount: fixture.fileCount, totalBytes: fixture.totalBytes ?? null, params: cityFixtureParams({ scale: EXPECTED.scale, format: 'b3dm' }) };
    const failReason = cdpErrors.length > 0
      ? `CDP 错误 ${cdpErrors.length} 条：${cdpErrors[0]}`
      : checkTrueRender(outcome, thresholds);
    if (failReason) return { ok: false, error: failReason, details };
    return { ok: true, error: null, details };
  },
};

