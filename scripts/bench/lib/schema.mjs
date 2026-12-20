/**
 * schema.mjs — bench 结果 schema（schemaVersion 1）的构造 / 校验 / 预算判定（纯函数）。
 *
 * 大白话：这里规定「体检报告单」长什么样——环境一栏（CPU/GPU/浏览器/视口）、每场景一栏
 * （加载耗时、GPU/CPU/帧时间的均值中位 p95、工作量、像素探针、清理结果、预算裁决）。
 * 所有函数都不碰浏览器、不碰网络，可在 node 单测里喂固定数据反复验。
 *
 * 专业版：`aggregateRepeats` 把同一场景多次重复（repeat）的逐帧样本做分位统计并跨重复取中位；
 * `evaluateSceneBudget` 实现设计稿 §4 的四档判定（硬失败 / 机器匹配回归 / 机器不匹配只告警 /
 * 基线离散度护栏）；`validateResult` 是落盘前的结构守卫。
 */
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { finiteValues, median, spreadPct, summarize } from './stats.mjs';

export const SCHEMA_VERSION = 1;
/** 退出码：0 全过 ｜ 1 场景硬失败 / 预算回归失败 ｜ 2 用法 / 内部异常 ｜ 3 环境不可用（无浏览器 / 无 adapter）。 */
export const EXIT = Object.freeze({ OK: 0, FAIL: 1, USAGE: 2, ENV: 3 });

export const DEFAULT_VIEWPORT = Object.freeze({ width: 1280, height: 720, dpr: 1, canvasWidth: 1280, canvasHeight: 720 });
export const DEFAULT_STATE = Object.freeze({
  width: 1280, height: 720, autoQuality: false, taa: false, postProcess: false, shadows: false, requestRenderMode: false,
});
/** 参与「判定值」与基线写入的指标路径（设计稿 §4）。 */
export const BUDGET_METRICS = Object.freeze(['gpu.medianMs', 'gpu.p95Ms', 'cpu.medianMs', 'cpu.p95Ms', 'frame.p95Ms', 'load.ms']);
export const REPEAT_VALUE_METRICS = Object.freeze(['gpu.medianMs', 'gpu.p95Ms', 'cpu.medianMs', 'cpu.p95Ms', 'load.ms', 'frame.medianMs', 'frame.p95Ms']);
export const MEMORY_DEFAULT = Object.freeze({ jsHeapMB: null, vramEstimateMB: null, note: 'Chromium performance.memory / 估算' });
export const BUDGET_VERDICTS = Object.freeze(['pass', 'fail', 'skipped']);
/**
 * GPU 样本可信度护栏（H2，设计 §3 distrust 口径；在 Node 端 summarize 层统一判定，与页面无关）：
 * - 有效样本里 `gpuMs <= 0` 的占比 > zeroRatioMax（GpuFrameTimer 在 q1<=q0 时给 0）；
 * - 或中位 `gpuMs > max(帧中位 × frameFactor + frameSlackMs, minAbsMs)`——绝对值下限 50 ms：
 *   去帧率限制后 GPU-bound 帧的 GPU 耗时（如 ~1 ms）本就大于 rAF 间隔（~0.2 ms），属正常，
 *   不能按帧时倍数误伤；只拦 >50 ms 级离谱值（此时帧时判据或绝对值下限总有一个兜住）。
 * 命中 → 丢弃 gpu 样本、timingSource = 'raf-fallback'、gpuFallbackReason = reason（gpu.timing 硬失败）。
 */
export const GPU_DISTRUST = Object.freeze({
  zeroRatioMax: 0.5,
  frameFactor: 1.5,
  frameSlackMs: 0.5,
  minAbsMs: 50,
  reason: 'implausible-gpu-samples',
});

/** 读点路径（`gpu.medianMs` / `load.ms`）；缺、非对象 → null。 */
export function getByPath(obj, dotted) {
  if (!obj || typeof obj !== 'object') return null;
  let cur = obj;
  for (const part of String(dotted).split('.')) {
    if (cur === null || cur === undefined || typeof cur !== 'object') return null;
    cur = cur[part];
  }
  return cur === undefined ? null : cur;
}

/**
 * 预算指标取值（设计稿 §4 的键空间）：`gpu.*` / `cpu.*` / `frame.*` / `fps` 相对 `scene.metrics`，
 * `load.ms` 相对场景条目本身（`scene.load.ms`）。先按条目直读，再回退到 metrics；非有限数 → null。
 */
export function resolveMetricValue(scene, metric) {
  const key = String(metric);
  const direct = finiteOrNull(getByPath(scene, key));
  if (direct !== null) return direct;
  return finiteOrNull(getByPath(scene && scene.metrics, key));
}

const finiteOrNull = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const strOrNull = (v) => (typeof v === 'string' && v.length > 0 ? v : null);

function slug(v) {
  const s = String(v ?? '').trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  return s || 'unknown';
}

/** 从 `Chrome/158.0.x` / `HeadlessChrome/158...` / `Edg/158` 里取主版本号。 */
export function browserMajorFromString(browser) {
  const m = /(?:Chrome|Chromium|Edg|HeadlessChrome)\/(\d+)/.exec(String(browser ?? ''))
    ?? /\/(\d+)[.\s]/.exec(String(browser ?? ''));
  return m ? Number(m[1]) : null;
}

/**
 * 机器指纹：`<vendor>-<architecture>-chrome<major>-<w>x<h>`（设计稿示例 nvidia-blackwell-chrome158-1280x720）。
 * 永不返回 null：无 adapter / 字段缺失时用 `unknown` 占位（保证 `--check` / `--write-baseline`
 * 的基线条目始终有键可用；`unknown-…` 不会命中 `nvidia-…` 参考机前缀）。
 */
export function makeGpuFingerprint({ adapter, browser, browserMajor, viewport } = {}) {
  const a = adapter && typeof adapter === 'object' ? adapter : {};
  const major = Number.isInteger(browserMajor) ? browserMajor : browserMajorFromString(browser);
  const w = finiteOrNull(viewport?.width) ?? DEFAULT_VIEWPORT.width;
  const h = finiteOrNull(viewport?.height) ?? DEFAULT_VIEWPORT.height;
  return `${slug(a.vendor)}-${slug(a.architecture)}-chrome${major ?? 'unknown'}-${w}x${h}`;
}

export function normalizeAdapter(adapter) {
  if (!adapter || typeof adapter !== 'object') return null;
  return {
    vendor: strOrNull(adapter.vendor),
    architecture: strOrNull(adapter.architecture),
    device: strOrNull(adapter.device),
    description: strOrNull(adapter.description),
    timestampQuery: adapter.timestampQuery === true,
    maxStorageBufferBindingSize: finiteOrNull(adapter.maxStorageBufferBindingSize),
    maxTextureDimension2D: finiteOrNull(adapter.maxTextureDimension2D),
  };
}

export function normalizeViewport(viewport) {
  const v = viewport && typeof viewport === 'object' ? viewport : {};
  const width = finiteOrNull(v.width) ?? DEFAULT_VIEWPORT.width;
  const height = finiteOrNull(v.height) ?? DEFAULT_VIEWPORT.height;
  return {
    width,
    height,
    dpr: finiteOrNull(v.dpr) ?? DEFAULT_VIEWPORT.dpr,
    canvasWidth: finiteOrNull(v.canvasWidth) ?? width,
    canvasHeight: finiteOrNull(v.canvasHeight) ?? height,
  };
}

/** vite 版本：读 `node_modules/vite/package.json`，读不到 → null（结果里如实记 null，不猜）。 */
export function readViteVersion(repoRoot) {
  try {
    const pkg = JSON.parse(fs.readFileSync(path.join(repoRoot, 'node_modules', 'vite', 'package.json'), 'utf8'));
    return typeof pkg.version === 'string' ? pkg.version : null;
  } catch {
    return null;
  }
}

/**
 * 组装 result.env。sessionEnv 来自 bench 会话里探到的浏览器 / adapter / 视口（可为空对象）。
 * @param {{ browser?: string|null, browserMajor?: number|null, browserPath?: string|null,
 *   adapter?: object|null, viewport?: object|null }} sessionEnv
 */
export function buildEnv(sessionEnv = {}, { repoRoot = process.cwd(), viteVersion } = {}) {
  const s = sessionEnv && typeof sessionEnv === 'object' ? sessionEnv : {};
  const cpus = typeof os.cpus === 'function' ? os.cpus() : [];
  const cpu = `${String((cpus[0] && cpus[0].model) || 'unknown').trim()}/${cpus.length}`;
  const adapter = normalizeAdapter(s.adapter);
  const viewport = normalizeViewport(s.viewport);
  const browser = strOrNull(s.browser);
  const browserMajor = Number.isInteger(s.browserMajor) ? s.browserMajor : browserMajorFromString(browser);
  return {
    node: process.version,
    os: `${os.platform()} ${os.release()}`,
    cpu,
    vite: viteVersion !== undefined ? viteVersion : readViteVersion(repoRoot),
    browser,
    browserPath: strOrNull(s.browserPath),
    adapter,
    viewport,
    viewportOverride: typeof s.viewportOverride === 'boolean' ? s.viewportOverride : null,
    gpuFingerprint: makeGpuFingerprint({ adapter, browser, browserMajor, viewport }),
  };
}

/** git 提交与脏树标记（git 不可用 → commit 'unknown'、dirty null）。 */
export function gitInfo(repoRoot = process.cwd()) {
  const run = (args) => {
    try {
      const r = spawnSync('git', args, { cwd: repoRoot, encoding: 'utf8', windowsHide: true, timeout: 20000 });
      return r.status === 0 ? String(r.stdout ?? '') : null;
    } catch {
      return null;
    }
  };
  const commit = (run(['rev-parse', 'HEAD']) ?? '').trim();
  const status = run(['status', '--porcelain']);
  return { commit: commit || 'unknown', dirty: status === null ? null : status.trim().length > 0 };
}

// ── 场景结果聚合（repeat → 单场景条目）────────────────────────────────────────

function normalizeProbes(probes) {
  const p = probes && typeof probes === 'object' ? probes : {};
  const strs = (a) => (Array.isArray(a) ? a.map((x) => String((x && x.message) || x)) : []);
  return {
    nonBgRatio: finiteOrNull(p.nonBgRatio),
    variance: finiteOrNull(p.variance),
    points: Array.isArray(p.points) ? p.points : [],
    means: p.means ?? null,
    pageErrors: strs(p.pageErrors),
    cdpErrors: strs(p.cdpErrors),
  };
}

function normalizeMemory(memory) {
  const m = memory && typeof memory === 'object' ? memory : {};
  return {
    jsHeapMB: finiteOrNull(m.jsHeapMB),
    vramEstimateMB: finiteOrNull(m.vramEstimateMB),
    note: typeof m.note === 'string' ? m.note : MEMORY_DEFAULT.note,
  };
}

/** 把单次 repeat 的 details 折成统一形状（metrics 分位 / load / probes / state / cleanup）。 */
export function summarizeRepeat(details) {
  const d = details && typeof details === 'object' ? details : {};
  // timingSource（场景协议）或 gpuSource（页面协议：'timestamp-query' | null）
  const declaredSource = d.timingSource ?? d.gpuSource ?? null;
  const gpuDeclared = declaredSource !== 'raf-fallback' && Array.isArray(d.gpuMs) && d.gpuMs.length > 0;
  const cpu = summarize(d.cpuMs);
  const frame = { source: 'rAF', ...summarize(d.frameMs) };
  let gpu = null;
  let gpuImplausible = false;
  if (gpuDeclared) {
    const raw = finiteValues(d.gpuMs);
    if (raw.length > 0) {
      const zeroRatio = raw.filter((v) => v <= 0).length / raw.length;
      const gMed = median(raw);
      const fMed = frame.medianMs;
      const tooSlowLimit = Math.max(
        (fMed ?? 0) * GPU_DISTRUST.frameFactor + GPU_DISTRUST.frameSlackMs,
        GPU_DISTRUST.minAbsMs,
      );
      const tooSlow = gMed !== null && gMed > tooSlowLimit;
      if (zeroRatio > GPU_DISTRUST.zeroRatioMax || tooSlow) {
        gpuImplausible = true;
      } else {
        gpu = { source: 'timestamp-query', ...summarize(raw) };
      }
    }
  }
  const fps = finiteOrNull(d.fps) ?? (frame.medianMs !== null && frame.medianMs > 0 ? 1000 / frame.medianMs : 0);
  const loadMs = finiteOrNull(d.load && d.load.ms) ?? finiteOrNull(d.loadMs) ?? finiteOrNull(d.ready && d.ready.loadMs);
  const fallbackReason = gpu ? null
    : (gpuImplausible ? GPU_DISTRUST.reason
      : (strOrNull(d.gpuFallbackReason)
        ?? (gpuDeclared ? 'no-valid-gpu-samples'
          : (declaredSource === 'raf-fallback' ? 'raf-fallback' : 'gpu-timing-unavailable'))));
  // probes（场景协议）或 probe（页面协议 runProbe() 返回值）；pageErrors / cdpErrors 可在顶层
  const probesSrc = d.probes && typeof d.probes === 'object' ? d.probes
    : (d.probe && typeof d.probe === 'object' ? d.probe : {});
  return {
    gpu,
    cpu,
    frame,
    fps,
    gpuFallbackReason: fallbackReason,
    load: { ms: loadMs, readyCriterion: typeof d.load?.readyCriterion === 'string' ? d.load.readyCriterion : '' },
    workload: d.workload && typeof d.workload === 'object' ? d.workload : {},
    probes: normalizeProbes({
      ...probesSrc,
      pageErrors: probesSrc.pageErrors ?? d.pageErrors,
      cdpErrors: probesSrc.cdpErrors ?? d.cdpErrors,
    }),
    state: { ...DEFAULT_STATE, ...(d.state && typeof d.state === 'object' ? d.state : {}) },
    memory: normalizeMemory(d.memory),
    cleanup: d.cleanup && typeof d.cleanup === 'object' ? d.cleanup : null,
    // 场景附加信息（原样透传到 result.json；不参与统计/预算）
    lod: d.lod && typeof d.lod === 'object' ? d.lod : null,
    fixture: d.fixture && typeof d.fixture === 'object' ? d.fixture : null,
  };
}

const GPU_KEYS = ['samples', 'meanMs', 'medianMs', 'p95Ms', 'minMs', 'maxMs'];
const BASIC_KEYS = ['samples', 'meanMs', 'medianMs', 'p95Ms'];

function medianAcross(values) {
  const vals = values.filter((v) => typeof v === 'number' && Number.isFinite(v));
  return vals.length ? median(vals) : null;
}

function mergeMetricObjs(objs, keys, source) {
  const out = source !== undefined ? { source } : {};
  for (const k of keys) {
    const vals = objs.map((o) => (o ? o[k] : null)).filter((v) => typeof v === 'number' && Number.isFinite(v));
    if (k === 'samples') out[k] = vals.length ? Math.round(median(vals)) : 0;
    else out[k] = vals.length ? median(vals) : null;
  }
  return out;
}

function uniqueStrings(arrays) {
  const out = [];
  const seen = new Set();
  for (const a of arrays) {
    for (const s of Array.isArray(a) ? a : []) {
      const text = String(s);
      if (!seen.has(text)) { seen.add(text); out.push(text); }
    }
  }
  return out;
}

/** 清理是否干净（与 scripts/e2e/harness.mjs 的 cleanupIsClean 同一判据；此处独立实现避免 node 库耦合）。 */
export function isCleanupClean(c) {
  return !!c
    && c.chromeExited === true
    && (c.processScanSkipped === true || c.chromeProcessesRemaining === 0)
    && c.viteExited === true
    && c.profileRemoved === true
    && Array.isArray(c.killErrors) && c.killErrors.length === 0;
}

function repeatMetricValue(s, metric) {
  switch (metric) {
    case 'gpu.medianMs': return s.gpu ? s.gpu.medianMs : null;
    case 'gpu.p95Ms': return s.gpu ? s.gpu.p95Ms : null;
    case 'cpu.medianMs': return s.cpu ? s.cpu.medianMs : null;
    case 'cpu.p95Ms': return s.cpu ? s.cpu.p95Ms : null;
    case 'frame.medianMs': return s.frame ? s.frame.medianMs : null;
    case 'frame.p95Ms': return s.frame ? s.frame.p95Ms : null;
    case 'load.ms': return s.load ? s.load.ms : null;
    default: return null;
  }
}

function mergeSummaries(sums) {
  const first = sums[0];
  const gpu = sums.every((s) => s.gpu) ? mergeMetricObjs(sums.map((s) => s.gpu), GPU_KEYS, 'timestamp-query') : null;
  const cpu = mergeMetricObjs(sums.map((s) => s.cpu), BASIC_KEYS);
  const frame = mergeMetricObjs(sums.map((s) => s.frame), BASIC_KEYS, 'rAF');
  const fpsVals = sums.map((s) => s.fps).filter((v) => typeof v === 'number' && Number.isFinite(v));
  const loadVals = sums.map((s) => s.load.ms).filter((v) => typeof v === 'number' && Number.isFinite(v));
  const nonBg = sums.map((s) => s.probes.nonBgRatio).filter((v) => v !== null);
  const vari = sums.map((s) => s.probes.variance).filter((v) => v !== null);
  const probes = {
    nonBgRatio: nonBg.length ? Math.min(...nonBg) : null,
    variance: vari.length ? Math.min(...vari) : null,
    points: sums.flatMap((s) => s.probes.points),
    means: first.probes.means,
    pageErrors: uniqueStrings(sums.map((s) => s.probes.pageErrors)),
    cdpErrors: uniqueStrings(sums.map((s) => s.probes.cdpErrors)),
  };
  const cleanups = sums.map((s) => s.cleanup).filter(Boolean);
  const cleanup = cleanups.find((c) => !isCleanupClean(c)) ?? cleanups[0] ?? null;
  const repeatValues = {};
  for (const metric of REPEAT_VALUE_METRICS) {
    const vals = sums.map((s) => repeatMetricValue(s, metric)).filter((v) => typeof v === 'number' && Number.isFinite(v));
    if (vals.length) repeatValues[metric] = vals;
  }
  const metrics = {
    gpu, cpu, frame,
    fps: fpsVals.length ? median(fpsVals) : 0,
    timingSource: gpu ? 'timestamp-query' : 'raf-fallback',
  };
  if (!gpu) {
    metrics.gpuFallbackReason = sums.map((s) => s.gpuFallbackReason).find(Boolean) ?? 'gpu-timing-unavailable';
  }
  return {
    metrics,
    load: { ms: loadVals.length ? median(loadVals) : null, readyCriterion: first.load.readyCriterion },
    workload: first.workload,
    probes,
    state: first.state,
    memory: first.memory,
    cleanup,
    lod: first.lod,
    fixture: first.fixture,
    repeatValues,
  };
}

/** 耗时规范化：非有限 / 负数 → 0（失败路径也产出 schema 合法的 durationMs）。 */
function normDuration(ms) {
  return typeof ms === 'number' && Number.isFinite(ms) && ms > 0 ? ms : 0;
}

/** 空 / 失败场景条目的统一骨架（metrics 全空、probes 空、cleanup null）。 */
export function emptySceneEntry(name, { budgetKey = null, config = {}, error = null, skipped = false, skipReason = null } = {}) {
  return {
    name,
    budgetKey: budgetKey ?? name,
    ok: error === null,
    skipped,
    skipReason,
    error,
    durationMs: 0,
    config: {
      warmupFrames: finiteOrNull(config.warmupFrames) ?? 0,
      sampleFrames: finiteOrNull(config.sampleFrames) ?? 0,
      repeat: finiteOrNull(config.repeat) ?? 1,
    },
    load: { ms: null, readyCriterion: '' },
    metrics: {
      gpu: null,
      cpu: { samples: 0, meanMs: null, medianMs: null, p95Ms: null },
      frame: { source: 'rAF', samples: 0, meanMs: null, medianMs: null, p95Ms: null },
      fps: 0,
      timingSource: 'raf-fallback',
      gpuFallbackReason: null,
    },
    workload: {},
    probes: normalizeProbes({}),
    state: { ...DEFAULT_STATE },
    memory: { ...MEMORY_DEFAULT },
    cleanup: null,
    lod: null,
    fixture: null,
    repeatCount: 0,
    repeatValues: {},
    budget: null,
  };
}

function assembleEntry({ name, budgetKey, variant, sums, config, durationMs }) {
  const safeDuration = normDuration(durationMs);
  if (sums.length === 0) {
    return {
      ...emptySceneEntry(name, { budgetKey, config }),
      variant,
      ok: false,
      error: 'no-repeat-details',
      durationMs: safeDuration,
    };
  }
  const merged = mergeSummaries(sums);
  return {
    name,
    budgetKey,
    variant,
    ok: true,
    skipped: false,
    skipReason: null,
    error: null,
    durationMs: safeDuration,
    config: {
      warmupFrames: finiteOrNull(config.warmupFrames) ?? 0,
      sampleFrames: finiteOrNull(config.sampleFrames) ?? 0,
      repeat: finiteOrNull(config.repeat) ?? sums.length,
    },
    ...merged,
    repeatCount: sums.length,
    budget: null,
  };
}

/**
 * 把同一场景的 repeat 次 details 聚合成结果条目数组。
 * - details 无 `variants` → 1 条（name = sceneName）；
 * - details 带 `variants: { static: {...}, orbit: {...} }`（S4 两变体）→ 每变体 1 条
 *   （name = `${sceneName}:${variant}`，budgetKey = `${baseKey}:${variant}`）。
 * `ok` / `error` 由调用方按场景执行结果覆写。
 */
export function aggregateRepeats(sceneName, repeatDetails, { budgetKey = null, config = {}, durationMs = 0 } = {}) {
  const baseKey = budgetKey ?? sceneName;
  const safeDuration = normDuration(durationMs);
  const list = (Array.isArray(repeatDetails) ? repeatDetails : []).filter((d) => d && typeof d === 'object');
  if (list.length === 0) {
    return [{ ...emptySceneEntry(sceneName, { budgetKey: baseKey, config }), ok: false, error: 'no-repeat-details', durationMs: safeDuration }];
  }
  const variantNames = [];
  for (const d of list) {
    if (d.variants && typeof d.variants === 'object') {
      for (const k of Object.keys(d.variants)) {
        if (!variantNames.includes(k)) variantNames.push(k);
      }
    }
  }
  if (variantNames.length === 0) {
    const sums = list.map(summarizeRepeat);
    return [assembleEntry({ name: sceneName, budgetKey: baseKey, variant: null, sums, config, durationMs: safeDuration })];
  }
  // 场景级附加信息（lod / fixture）通常挂在 details 外层而非各变体里 → 透传到每条变体条目
  const outerLod = list.find((d) => d.lod && typeof d.lod === 'object');
  const outerFixture = list.find((d) => d.fixture && typeof d.fixture === 'object');
  return variantNames.map((variant) => {
    const sums = list
      .map((d) => (d.variants && typeof d.variants === 'object' ? d.variants[variant] : null))
      .filter((v) => v && typeof v === 'object')
      .map(summarizeRepeat);
    const entry = assembleEntry({
      name: `${sceneName}:${variant}`,
      budgetKey: `${baseKey}:${variant}`,
      variant,
      sums,
      config,
      durationMs: safeDuration,
    });
    if (!entry.lod && outerLod) entry.lod = outerLod.lod;
    if (!entry.fixture && outerFixture) entry.fixture = outerFixture.fixture;
    return entry;
  });
}

// ── 结构校验 ────────────────────────────────────────────────────────────────

const isObj = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const isFiniteNum = (v) => typeof v === 'number' && Number.isFinite(v);
const isInt = (v, min = 0) => Number.isInteger(v) && v >= min;

function checkFields(obj, prefix, spec, errors) {
  for (const [key, test] of spec) {
    if (!test(obj[key])) errors.push(`${prefix}.${key}: 字段缺失或类型不符（收到 ${JSON.stringify(obj[key])}）`);
  }
}

function validateEnv(env, errors) {
  if (!isObj(env)) { errors.push('env: 缺失或不是对象'); return; }
  const nullableStr = (v) => v === null || typeof v === 'string';
  checkFields(env, 'env', [
    ['node', (v) => typeof v === 'string' && v.length > 0],
    ['os', (v) => typeof v === 'string' && v.length > 0],
    ['cpu', (v) => typeof v === 'string' && v.length > 0],
    ['vite', nullableStr],
    ['browser', nullableStr],
    ['browserPath', nullableStr],
    ['adapter', (v) => v === null || isObj(v)],
    ['viewport', isObj],
    ['gpuFingerprint', nullableStr],
  ], errors);
  if (isObj(env.adapter)) {
    checkFields(env.adapter, 'env.adapter', [
      ['vendor', (v) => v === null || typeof v === 'string'],
      ['architecture', (v) => v === null || typeof v === 'string'],
      ['device', (v) => v === null || typeof v === 'string'],
      ['description', (v) => v === null || typeof v === 'string'],
      ['timestampQuery', (v) => typeof v === 'boolean'],
      ['maxStorageBufferBindingSize', (v) => v === null || isFiniteNum(v)],
      ['maxTextureDimension2D', (v) => v === null || isFiniteNum(v)],
    ], errors);
  }
  if (isObj(env.viewport)) {
    checkFields(env.viewport, 'env.viewport', [
      ['width', (v) => isFiniteNum(v) && v > 0],
      ['height', (v) => isFiniteNum(v) && v > 0],
      ['dpr', (v) => isFiniteNum(v) && v > 0],
      ['canvasWidth', (v) => isFiniteNum(v) && v >= 0],
      ['canvasHeight', (v) => isFiniteNum(v) && v >= 0],
    ], errors);
  }
  if (env.viewportOverride !== undefined && env.viewportOverride !== null && typeof env.viewportOverride !== 'boolean') {
    errors.push('env.viewportOverride: 须为布尔或 null');
  }
}

function validateMetrics(metrics, prefix, errors) {
  if (!isObj(metrics)) { errors.push(`${prefix}: 缺失或不是对象`); return; }
  if (metrics.gpu !== null) {
    if (!isObj(metrics.gpu)) errors.push(`${prefix}.gpu: 须为 null 或对象`);
    else {
      checkFields(metrics.gpu, `${prefix}.gpu`, [
        ['source', (v) => typeof v === 'string'],
        ['samples', (v) => isInt(v, 0)],
        ['meanMs', (v) => v === null || isFiniteNum(v)],
        ['medianMs', (v) => v === null || isFiniteNum(v)],
        ['p95Ms', (v) => v === null || isFiniteNum(v)],
        ['minMs', (v) => v === null || isFiniteNum(v)],
        ['maxMs', (v) => v === null || isFiniteNum(v)],
      ], errors);
    }
  }
  for (const key of ['cpu', 'frame']) {
    const m = metrics[key];
    if (!isObj(m)) { errors.push(`${prefix}.${key}: 缺失或不是对象`); continue; }
    const spec = [
      ['samples', (v) => isInt(v, 0)],
      ['meanMs', (v) => v === null || isFiniteNum(v)],
      ['medianMs', (v) => v === null || isFiniteNum(v)],
      ['p95Ms', (v) => v === null || isFiniteNum(v)],
    ];
    if (key === 'frame') spec.unshift(['source', (v) => typeof v === 'string']);
    checkFields(m, `${prefix}.${key}`, spec, errors);
  }
  if (!(isFiniteNum(metrics.fps) && metrics.fps >= 0)) errors.push(`${prefix}.fps: 须为 >= 0 的有限数`);
}

function validateBudget(budget, prefix, errors) {
  if (!isObj(budget)) { errors.push(`${prefix}: 缺失或不是对象`); return; }
  checkFields(budget, prefix, [
    ['applied', (v) => typeof v === 'boolean'],
    ['machineMatch', (v) => typeof v === 'boolean'],
    ['checks', Array.isArray],
    ['verdict', (v) => BUDGET_VERDICTS.includes(v)],
  ], errors);
  if (Array.isArray(budget.checks)) {
    budget.checks.forEach((c, i) => {
      if (!isObj(c)) { errors.push(`${prefix}.checks[${i}]: 须为对象`); return; }
      if (typeof c.metric !== 'string' || c.metric.length === 0) errors.push(`${prefix}.checks[${i}].metric: 须为非空字符串`);
      if (typeof c.verdict !== 'string') errors.push(`${prefix}.checks[${i}].verdict: 须为字符串`);
    });
  }
}

/**
 * 校验 result.json 结构（schemaVersion 1）。返回 `{ ok, errors }`，不抛。
 */
export function validateResult(result) {
  const errors = [];
  if (!isObj(result)) return { ok: false, errors: ['result: 顶层须为对象'] };
  if (result.schemaVersion !== SCHEMA_VERSION) errors.push(`schemaVersion: 须为 ${SCHEMA_VERSION}`);
  if (typeof result.runId !== 'string' || result.runId.length === 0) errors.push('runId: 须为非空字符串');
  if (typeof result.startedAt !== 'string' || Number.isNaN(Date.parse(result.startedAt))) errors.push('startedAt: 须为 ISO 时间字符串');
  if (!(isFiniteNum(result.durationMs) && result.durationMs >= 0)) errors.push('durationMs: 须为 >= 0 的有限数');
  if (!isObj(result.git)) errors.push('git: 缺失或不是对象');
  else {
    if (typeof result.git.commit !== 'string' || result.git.commit.length === 0) errors.push('git.commit: 须为非空字符串');
    if (!(result.git.dirty === null || typeof result.git.dirty === 'boolean')) errors.push('git.dirty: 须为布尔或 null');
  }
  validateEnv(result.env, errors);
  if (!Array.isArray(result.scenes)) errors.push('scenes: 须为数组');
  else {
    result.scenes.forEach((s, i) => {
      const p = `scenes[${i}]`;
      if (!isObj(s)) { errors.push(`${p}: 须为对象`); return; }
      if (typeof s.name !== 'string' || s.name.length === 0) errors.push(`${p}.name: 须为非空字符串`);
      if (typeof s.ok !== 'boolean') errors.push(`${p}.ok: 须为布尔`);
      if (typeof s.skipped !== 'boolean') errors.push(`${p}.skipped: 须为布尔`);
      if (!(s.skipReason === null || typeof s.skipReason === 'string')) errors.push(`${p}.skipReason: 须为字符串或 null`);
      if (!(s.error === null || typeof s.error === 'string')) errors.push(`${p}.error: 须为字符串或 null`);
      if (!(isFiniteNum(s.durationMs) && s.durationMs >= 0)) errors.push(`${p}.durationMs: 须为 >= 0 的有限数`);
      if (!isObj(s.config)) errors.push(`${p}.config: 缺失或不是对象`);
      else {
        checkFields(s.config, `${p}.config`, [
          ['warmupFrames', (v) => isInt(v, 0)],
          ['sampleFrames', (v) => isInt(v, 0)],
          ['repeat', (v) => isInt(v, 1)],
        ], errors);
      }
      if (!isObj(s.load)) errors.push(`${p}.load: 缺失或不是对象`);
      else {
        if (!(s.load.ms === null || isFiniteNum(s.load.ms))) errors.push(`${p}.load.ms: 须为有限数或 null`);
        if (typeof s.load.readyCriterion !== 'string') errors.push(`${p}.load.readyCriterion: 须为字符串`);
      }
      validateMetrics(s.metrics, `${p}.metrics`, errors);
      if (!isObj(s.workload)) errors.push(`${p}.workload: 缺失或不是对象`);
      if (!isObj(s.probes)) errors.push(`${p}.probes: 缺失或不是对象`);
      else {
        if (!(s.probes.nonBgRatio === null || isFiniteNum(s.probes.nonBgRatio))) errors.push(`${p}.probes.nonBgRatio: 须为有限数或 null`);
        if (!(s.probes.variance === null || isFiniteNum(s.probes.variance))) errors.push(`${p}.probes.variance: 须为有限数或 null`);
        if (!Array.isArray(s.probes.pageErrors)) errors.push(`${p}.probes.pageErrors: 须为数组`);
        if (!Array.isArray(s.probes.cdpErrors)) errors.push(`${p}.probes.cdpErrors: 须为数组`);
      }
      if (!isObj(s.state)) errors.push(`${p}.state: 缺失或不是对象`);
      if (!isObj(s.memory)) errors.push(`${p}.memory: 缺失或不是对象`);
      if (s.cleanup !== null) {
        if (!isObj(s.cleanup)) errors.push(`${p}.cleanup: 须为对象或 null`);
        else {
          if (s.cleanup.chromeExited !== undefined && typeof s.cleanup.chromeExited !== 'boolean') {
            errors.push(`${p}.cleanup.chromeExited: 须为布尔`);
          }
          if (s.cleanup.killErrors !== undefined && !Array.isArray(s.cleanup.killErrors)) {
            errors.push(`${p}.cleanup.killErrors: 须为数组`);
          }
        }
      }
      validateBudget(s.budget, `${p}.budget`, errors);
    });
  }
  if (!Array.isArray(result.comparisons)) errors.push('comparisons: 须为数组');
  if (!isObj(result.check)) errors.push('check: 缺失或不是对象');
  else {
    checkFields(result.check, 'check', [
      ['ok', (v) => typeof v === 'boolean'],
      ['sceneFailures', (v) => isInt(v, 0)],
      ['budgetFailures', (v) => isInt(v, 0)],
      ['warnings', Array.isArray],
    ], errors);
  }
  return { ok: errors.length === 0, errors };
}

/**
 * 校验场景注册表：数组、名字唯一、requires/run 齐；requireBudget 时检查
 * budgetKey（缺省 name）已登记在 budgets.scenes。
 */
export function validateSceneRegistry(scenes, budgets = null, { requireBudget = false } = {}) {
  const errors = [];
  if (!Array.isArray(scenes)) return { ok: false, errors: ['scenes: 须为数组'] };
  const seen = new Set();
  scenes.forEach((s, i) => {
    const p = `scenes[${i}]`;
    if (!s || typeof s !== 'object') { errors.push(`${p}: 须为对象`); return; }
    if (typeof s.name !== 'string' || s.name.trim().length === 0) errors.push(`${p}.name: 须为非空字符串`);
    else if (seen.has(s.name)) errors.push(`${p}.name: 重复的场景名 ${JSON.stringify(s.name)}`);
    else seen.add(s.name);
    if (typeof s.requires !== 'function') errors.push(`${p}.requires: 须为函数`);
    if (typeof s.run !== 'function') errors.push(`${p}.run: 须为函数`);
    if (s.budgetKey !== undefined && (typeof s.budgetKey !== 'string' || s.budgetKey.length === 0)) {
      errors.push(`${p}.budgetKey: 给了就必须是非空字符串`);
    }
    if (requireBudget) {
      const key = typeof s.budgetKey === 'string' && s.budgetKey ? s.budgetKey : s.name;
      const table = budgets && isObj(budgets) && isObj(budgets.scenes) ? budgets.scenes : null;
      if (!table) errors.push(`${p}: budgets.scenes 缺失`);
      else if (!Object.prototype.hasOwnProperty.call(table, key)) errors.push(`${p}: budgetKey ${JSON.stringify(key)} 未登记在 budgets.json`);
    }
  });
  return { ok: errors.length === 0, errors };
}

// ── 预算判定（设计稿 §4）────────────────────────────────────────────────────

/** minValidSamples 缺省统一值（数值形式即旧行为）。 */
export const DEFAULT_MIN_VALID_SAMPLES = 60;
const SAMPLE_METRICS = Object.freeze(['gpu', 'cpu', 'frame']);

/**
 * 按指标解析有效样本门槛（schemaVersion 1 兼容扩展）：
 * - `minValidSamples: 60`（数值）→ 三个指标统一用该值；
 * - `minValidSamples: { gpu?, cpu?, frame? }`（对象）→ 按指标覆写，未写的指标沿用统一值。
 * 合并顺序：硬缺省 60 → `budgets.defaults.minValidSamples` → 场景段 `bcfg.minValidSamples`
 *（场景对象按指标覆盖，场景数值覆盖全部指标）。非法 / 缺失 / 非有限值忽略（回落下一层）。
 * @returns {{ gpu: number, cpu: number, frame: number }}
 */
export function resolveMinValidSamples(bcfg = {}, defaults = {}) {
  const base = { gpu: DEFAULT_MIN_VALID_SAMPLES, cpu: DEFAULT_MIN_VALID_SAMPLES, frame: DEFAULT_MIN_VALID_SAMPLES };
  const applyLayer = (cfg) => {
    if (cfg === null || cfg === undefined) return;
    if (typeof cfg === 'number' && Number.isFinite(cfg) && cfg >= 0) {
      for (const m of SAMPLE_METRICS) base[m] = cfg;
    } else if (isObj(cfg)) {
      for (const m of SAMPLE_METRICS) {
        const v = finiteOrNull(cfg[m]);
        if (v !== null && v >= 0) base[m] = v;
      }
    }
  };
  applyLayer(isObj(defaults) ? defaults.minValidSamples : undefined);
  applyLayer(isObj(bcfg) ? bcfg.minValidSamples : undefined);
  return base;
}

/**
 * 单场景预算裁决。返回 `{ budget, warnings }`（纯函数，不改 scene）。
 * 硬失败（任何机器）：场景 error / pageErrors / cdpErrors / 探针不达标 / cleanup 不净 /
 *   有效样本 < minValidSamples / GPU 计时回退（含样本不可信 implausible-gpu-samples）。
 * `check=true` 时追加：
 *   - 机器匹配（gpuFingerprint 在 baselines 有键且有该场景段）：相对回归（pct + minAbsMs，按指标 spread 护栏：
 *     仅离散度 > maxBaselineSpreadPct 的指标把回归失败降为 warning）与绝对上限（仅参考机：指纹匹配
 *     budgets.referenceMachine 的前缀 / 浏览器主版本；不匹配记 limits-skipped-nonreference 警告）；
 *   - 机器不匹配：warning `baseline-missing`；`requireBaseline` 时降为失败；
 *   - 场景被 requires() 跳过：check 模式视为失败（scene.skipped 硬失败），collect 模式只记 skipped。
 */
export function evaluateSceneBudget(scene, {
  budgets = {},
  baselines = {},
  gpuFingerprint = null,
  check = false,
  requireBaseline = false,
  keys = null,
  baselineKeys = null,
} = {}) {
  const warnings = [];
  if (!scene || typeof scene !== 'object') {
    return { budget: { applied: false, machineMatch: false, baselineKey: null, checks: [], verdict: 'skipped', warnings }, warnings };
  }
  if (scene.skipped) {
    // --check 模式下 requires() 跳过 = 失败（夹具 / 资产缺失不该在门禁里伪装成通过）；collect 模式只记 skipped
    if (check) {
      const reason = String(scene.skipReason ?? 'requires-failed');
      warnings.push(`skipped-fails-check:${scene.name}:${reason}`);
      return {
        budget: {
          applied: true, checkMode: 'check', machineMatch: false,
          baselineKey: typeof gpuFingerprint === 'string' ? gpuFingerprint : null,
          checks: [{ metric: 'scene.skipped', kind: 'hard', value: true, verdict: 'fail', reason }],
          verdict: 'fail', warnings,
        },
        warnings,
      };
    }
    return {
      budget: {
        applied: false, checkMode: 'collect', machineMatch: false,
        baselineKey: typeof gpuFingerprint === 'string' ? gpuFingerprint : null,
        checks: [], verdict: 'skipped', warnings,
      },
      warnings,
    };
  }
  const defaults = isObj(budgets.defaults) ? budgets.defaults : {};
  const sceneTable = isObj(budgets.scenes) ? budgets.scenes : {};
  const candidates = (Array.isArray(keys) && keys.length ? keys : [scene.budgetKey, scene.name]).filter((k) => typeof k === 'string' && k.length > 0);
  // 基线查找键：变体条目只认自己的键（splats-1m:orbit），不回退到基场景（避免拿 static 基线比 orbit）
  const baseCandidates = (Array.isArray(baselineKeys) && baselineKeys.length
    ? baselineKeys
    : [scene.budgetKey, scene.name]).filter((k) => typeof k === 'string' && k.length > 0);
  const matchedKey = candidates.find((k) => isObj(sceneTable[k])) ?? null;
  const bcfg = matchedKey ? sceneTable[matchedKey] : {};
  const minValid = resolveMinValidSamples(bcfg, defaults);
  const probeCfg = { ...(isObj(defaults.probes) ? defaults.probes : {}), ...(isObj(bcfg.probes) ? bcfg.probes : {}) };
  const maxSpread = finiteOrNull(defaults.maxBaselineSpreadPct) ?? 25;
  const checks = [];

  // 1) 场景执行
  checks.push({
    metric: 'scene.ok', kind: 'hard', value: scene.ok === true,
    verdict: scene.ok === true ? 'pass' : 'fail',
    ...(scene.ok === true ? {} : { reason: scene.error ? String(scene.error).split('\n')[0] : 'scene failed' }),
  });
  // 2) 页面 / CDP 错误
  const pageErrors = Array.isArray(scene.probes?.pageErrors) ? scene.probes.pageErrors : [];
  checks.push({
    metric: 'probes.pageErrors', kind: 'hard', value: pageErrors.length, limitMax: 0,
    verdict: pageErrors.length === 0 ? 'pass' : 'fail',
    ...(pageErrors.length ? { reason: String(pageErrors[0]) } : {}),
  });
  const cdpErrors = Array.isArray(scene.probes?.cdpErrors) ? scene.probes.cdpErrors : [];
  checks.push({
    metric: 'probes.cdpErrors', kind: 'hard', value: cdpErrors.length, limitMax: 0,
    verdict: cdpErrors.length === 0 ? 'pass' : 'fail',
    ...(cdpErrors.length ? { reason: String(cdpErrors[0]) } : {}),
  });
  // 3) 像素探针（主探针 + points 数组逐点）
  const nonBgMin = finiteOrNull(probeCfg.nonBgRatioMin);
  const varMin = finiteOrNull(probeCfg.varianceMin);
  if (nonBgMin !== null || varMin !== null) {
    const probes = isObj(scene.probes) ? scene.probes : {};
    const pts = [probes].concat(Array.isArray(probes.points) ? probes.points.filter((p) => isObj(p)) : []);
    if (nonBgMin !== null) {
      const vals = pts.map((p) => finiteOrNull(p.nonBgRatio));
      const value = vals.some((v) => v === null) ? null : Math.min(...vals);
      const ok = value !== null && value >= nonBgMin;
      checks.push({
        metric: 'probes.nonBgRatio', kind: 'hard', value, limitMin: nonBgMin,
        verdict: ok ? 'pass' : 'fail',
        ...(ok ? {} : { reason: value === null ? 'probe-missing' : `${value} < ${nonBgMin}` }),
      });
    }
    if (varMin !== null) {
      const vals = pts.map((p) => finiteOrNull(p.variance));
      const value = vals.some((v) => v === null) ? null : Math.min(...vals);
      const ok = value !== null && value >= varMin;
      checks.push({
        metric: 'probes.variance', kind: 'hard', value, limitMin: varMin,
        verdict: ok ? 'pass' : 'fail',
        ...(ok ? {} : { reason: value === null ? 'probe-missing' : `${value} < ${varMin}` }),
      });
    }
  }
  // 4) 清理
  if (isObj(scene.cleanup)) {
    const clean = isCleanupClean(scene.cleanup);
    checks.push({
      metric: 'cleanup', kind: 'hard', value: clean,
      verdict: clean ? 'pass' : 'fail',
      ...(clean ? {} : { reason: 'cleanup not clean' }),
    });
  } else {
    warnings.push(`cleanup-missing:${scene.name}`);
  }
  // 4b) 采样窗兜底触顶（真渲染帧没等够 FRAMES 就撞到 200000 rAF / 60 s，或预热等待撞 30 s）→ 告警
  const sw = scene.state && typeof scene.state === 'object' && isObj(scene.state.samplingWindow) ? scene.state.samplingWindow : null;
  if (sw && sw.capped === true) warnings.push(`sampling-window-capped:${scene.name}`);
  if (sw && sw.warmupCapped === true) warnings.push(`sampling-warmup-capped:${scene.name}`);
  // 5) 有效样本数 + GPU 计时回退
  const gpu = isObj(scene.metrics?.gpu) ? scene.metrics.gpu : null;
  if (!gpu) {
    checks.push({
      metric: 'gpu.timing', kind: 'hard', value: 'raf-fallback', verdict: 'fail',
      reason: scene.metrics?.gpuFallbackReason ?? 'gpu-timing-unavailable',
    });
  } else {
    const n = finiteOrNull(gpu.samples) ?? 0;
    const min = minValid.gpu;
    checks.push({
      metric: 'samples.gpu', kind: 'hard', value: n, limitMin: min,
      verdict: n >= min ? 'pass' : 'fail',
      ...(n >= min ? {} : { reason: `${n} < ${min}` }),
    });
  }
  for (const key of ['cpu', 'frame']) {
    const obj = isObj(scene.metrics?.[key]) ? scene.metrics[key] : {};
    const n = finiteOrNull(obj.samples) ?? 0;
    const min = minValid[key];
    checks.push({
      metric: `samples.${key}`, kind: 'hard', value: n, limitMin: min,
      verdict: n >= min ? 'pass' : 'fail',
      ...(n >= min ? {} : { reason: n === 0 ? 'no-samples' : `${n} < ${min}` }),
    });
  }

  // 6) 相对回归 + 绝对上限（仅 --check）
  const fpKey = typeof gpuFingerprint === 'string' && gpuFingerprint ? gpuFingerprint : null;
  const machineMatch = !!(fpKey && isObj(baselines) && Object.prototype.hasOwnProperty.call(baselines, fpKey));
  const baselineTable = machineMatch ? baselines[fpKey] : null;
  const base = machineMatch && isObj(baselineTable)
    ? (baseCandidates.map((k) => baselineTable[k]).find((v) => isObj(v)) ?? null)
    : null;

  if (check) {
    if (!machineMatch) {
      const msg = `baseline-missing:${fpKey ?? 'no-gpu-fingerprint'}`;
      if (requireBaseline) checks.push({ metric: 'baseline', kind: 'hard', value: fpKey, verdict: 'fail', reason: msg });
      else warnings.push(`${msg}:${scene.name}`);
    } else if (!base) {
      const msg = `baseline-scene-missing:${fpKey}:${baseCandidates[0] ?? scene.name}`;
      if (requireBaseline) checks.push({ metric: 'baseline.scene', kind: 'hard', value: null, verdict: 'fail', reason: msg });
      else warnings.push(`${msg}:${scene.name}`);
    } else {
      const regression = isObj(bcfg.regression) ? bcfg.regression : {};
      const limits = isObj(bcfg.limits) ? bcfg.limits : {};
      // 噪声护栏按指标：基线条目带 `spreadPct: { metric: pct }` 时只降级离散度高的那个指标；
      // 旧基线只有场景级 `p95SpreadPct`（各指标最大）→ 兼容读取（全部指标沿用该值）
      const spreadMap = isObj(base.spreadPct) ? base.spreadPct : null;
      const legacySpread = finiteOrNull(base.p95SpreadPct);
      const spreadOf = (metric) => (spreadMap && Object.prototype.hasOwnProperty.call(spreadMap, metric)
        ? (finiteOrNull(spreadMap[metric]) ?? 0)
        : (legacySpread ?? 0));
      // 绝对上限只对参考机生效（M7）：referenceMachine 配了前缀 / 主版本时，指纹不匹配 → limits 跳过并告警；
      // 没配 referenceMachine → 保持旧行为（任何有基线的机器都判）
      const ref = isObj(budgets.referenceMachine) ? budgets.referenceMachine : null;
      const refPrefix = ref && typeof ref.gpuFingerprintPrefix === 'string' && ref.gpuFingerprintPrefix ? ref.gpuFingerprintPrefix : null;
      const refBrowserMajor = ref ? finiteOrNull(ref.browserMajor) : null;
      let isReference = true;
      if (refPrefix !== null || refBrowserMajor !== null) {
        const majorMatch = fpKey ? /-chrome(\d+)-/.exec(fpKey) : null;
        const major = majorMatch ? Number(majorMatch[1]) : null;
        isReference = (refPrefix === null || (fpKey !== null && fpKey.startsWith(refPrefix)))
          && (refBrowserMajor === null || major === refBrowserMajor);
      }
      const hasLimits = Object.values(limits).some((l) => isObj(l) && l.max !== null && l.max !== undefined);
      if (!isReference && hasLimits) warnings.push(`limits-skipped-nonreference:${scene.name}:${fpKey ?? 'no-gpu-fingerprint'}`);
      const metricNames = [...new Set([...Object.keys(regression), ...Object.keys(limits)])];
      for (const metric of metricNames) {
        const value = resolveMetricValue(scene, metric);
        const rule = regression[metric];
        if (isObj(rule)) {
          const baseVal = finiteOrNull(base[metric]);
          const pct = finiteOrNull(rule.pct) ?? 20;
          const minAbs = finiteOrNull(rule.minAbsMs) ?? 0;
          if (value === null || baseVal === null) {
            checks.push({
              metric, kind: 'regression', value, baseline: baseVal, regressionPct: pct,
              verdict: baseVal === null ? 'skip' : 'fail',
              reason: baseVal === null ? 'baseline-metric-missing' : 'metric-missing',
            });
          } else {
            // 回归判据（设计 §4）：delta > base × pct% 且 delta > minAbsMs ≡ delta > max(base×pct%, minAbsMs)
            const regressed = value > baseVal * (1 + pct / 100) && (value - baseVal) > minAbs;
            const spread = spreadOf(metric);
            const noisy = spread > maxSpread;
            let verdict = regressed ? 'fail' : 'pass';
            let reason;
            if (regressed && noisy) {
              verdict = 'warn';
              reason = `baseline-spread-high:${spread.toFixed(1)}%>${maxSpread}%`;
              warnings.push(`spread-guard:${scene.name}:${metric}:${spread.toFixed(1)}%>${maxSpread}%`);
            }
            checks.push({
              metric, kind: 'regression', value, baseline: baseVal, regressionPct: pct, minAbsMs: minAbs,
              baselineSpreadPct: spread, verdict,
              ...(reason ? { reason } : {}),
            });
          }
        }
        const lim = limits[metric];
        if (isReference && isObj(lim) && lim.max !== null && lim.max !== undefined) {
          const maxAllowed = finiteOrNull(lim.max);
          if (maxAllowed === null) continue;
          if (value === null) {
            checks.push({ metric, kind: 'limit', value: null, limitMax: maxAllowed, verdict: 'skip', reason: 'metric-missing' });
          } else {
            checks.push({
              metric, kind: 'limit', value, limitMax: maxAllowed,
              verdict: value <= maxAllowed ? 'pass' : 'fail',
              ...(value <= maxAllowed ? {} : { reason: `${value} > ${maxAllowed}` }),
            });
          }
        }
      }
    }
  }

  const verdict = checks.some((c) => c.verdict === 'fail') ? 'fail' : 'pass';
  const budget = {
    applied: true,
    checkMode: check ? 'check' : 'collect',
    machineMatch,
    baselineKey: fpKey,
    matchedBudgetKey: matchedKey,
    checks,
    verdict,
    warnings,
  };
  return { budget, warnings };
}

/** 汇总顶层 check 段：`{ ok, sceneFailures, budgetFailures, skipped, warnings }`。 */
export function summarizeCheck(scenes, extraWarnings = []) {
  const warnings = [];
  const add = (w) => { if (typeof w === 'string' && w && !warnings.includes(w)) warnings.push(w); };
  for (const w of Array.isArray(extraWarnings) ? extraWarnings : []) add(w);
  let sceneFailures = 0;
  let budgetFailures = 0;
  let skipped = 0;
  for (const s of Array.isArray(scenes) ? scenes : []) {
    if (!s || typeof s !== 'object') continue;
    if (s.skipped) skipped++;
    else if (s.ok !== true) sceneFailures++;
    if (s.budget && s.budget.verdict === 'fail') budgetFailures++;
    for (const w of s.budget && Array.isArray(s.budget.warnings) ? s.budget.warnings : []) add(w);
  }
  return { ok: sceneFailures === 0 && budgetFailures === 0, sceneFailures, budgetFailures, skipped, warnings };
}

/**
 * 最终退出码（run.mjs 唯一出口）：
 * - 3 环境不可用（浏览器缺失 / 无 adapter，且没有任何成功场景）——优先；
 * - 2 schema 校验失败且没有任何场景条目（真内部异常）；
 * - 1 有场景结果但 check 或 schema 校验失败（场景失败 + 校验失败仍是 1，不升级成 2）；
 * - 0 通过（可有 warnings）。
 * 用法 / 内部异常由 run.mjs 顶层 catch 直接返回 2，不经本函数。
 */
export function computeExitCode({ envUnavailable = false, okSceneCount = 0, sceneCount = 0, checkOk = true, validationOk = true } = {}) {
  if (envUnavailable && okSceneCount === 0) return EXIT.ENV;
  if (!validationOk) return sceneCount > 0 ? EXIT.FAIL : EXIT.USAGE;
  if (!checkOk) return EXIT.FAIL;
  return EXIT.OK;
}

/**
 * 生成写入 baselines.json 的单场景基线：指标中位值 + 按指标的 repeat 离散度 `spreadPct: { metric: pct }`
 * （噪声护栏只降级该指标）；`p95SpreadPct` 保留为各指标最大离散度（兼容旧读取方）。
 */
export function buildBaselineEntry(scene) {
  const out = {};
  for (const metric of [...BUDGET_METRICS, 'frame.medianMs']) {
    const v = resolveMetricValue(scene, metric);
    if (v !== null) out[metric] = v;
  }
  const perMetric = {};
  const spreads = [];
  for (const metric of BUDGET_METRICS) {
    const vals = scene.repeatValues && scene.repeatValues[metric];
    const s = Array.isArray(vals) && vals.length >= 2 ? spreadPct(vals) : 0;
    perMetric[metric] = s;
    spreads.push(s);
  }
  out.spreadPct = perMetric;
  out.p95SpreadPct = spreads.length ? Math.max(...spreads) : 0;
  return out;
}
