#!/usr/bin/env node
/**
 * run.mjs — 性能基准套件唯一入口：参数 → 场景（串行）→ 统计聚合 → 预算判定 → result.json / report.md。
 *
 * 用法：node scripts/bench/run.mjs [--list] [--scene a,b] [--json] [--out dir] [--repeat n]
 *        [--warmup n] [--frames n] [--check] [--require-baseline] [--write-baseline] [--force]
 *        [--update-fixtures] [--keep] [--compare <prev.json>] [--help]
 *
 * 退出码：0 全部通过（可有 warnings）｜1 场景硬失败或预算/回归失败｜2 用法 / 内部异常｜
 *         3 环境不可用（找不到浏览器 / 无 WebGPU adapter；显式红，不伪装 skip）。
 *
 * 场景契约（scripts/bench/scenes/index.mjs 默认导出数组）：
 *   { name: string, budgetKey?: string, requires(): { ok, reason? } | Promise<...>,
 *     run(ctx): Promise<{ ok: boolean, error?: string|null, details?: object }> }
 *   ctx = { log, runDir, repeat, warmup, frames, args, repoRoot, scene, repeatIndex }
 *   details（可选字段，全部按设计稿 §2）：gpuMs/cpuMs/frameMs 逐帧数组、timingSource、
 *   gpuFallbackReason、load:{ms,readyCriterion}、workload、probes:{nonBgRatio,variance,points,
 *   means,pageErrors,cdpErrors}、state、memory、cleanup、variants:{ name: details }。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs, UsageError, HELP_TEXT } from './lib/args.mjs';
import { EXIT, SCHEMA_VERSION, aggregateRepeats, buildBaselineEntry, buildEnv, computeExitCode, emptySceneEntry,
  evaluateSceneBudget, gitInfo, summarizeCheck, validateResult, validateSceneRegistry } from './lib/schema.mjs';
import { buildCompareSummary, renderReport } from './lib/report.mjs';
import { REPO, rel, findBrowser, getSessionEnv, resetSessionEnv, withBenchSession } from './lib/session.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BUDGETS_FILE = path.join(HERE, 'budgets.json');
const BASELINES_FILE = path.join(HERE, 'baselines.json');
const SCENES_INDEX = path.join(HERE, 'scenes', 'index.mjs');
const DEFAULT_RUN_ROOT = path.join(REPO, '.omc', 'tmp', 'bench');

const ENV_UNAVAILABLE_RE = /no-adapter|WebGPU is not supported|Failed to obtain WebGPU adapter|WebGPU adapter|找不到 Chrome|E2E_BROWSER|no-canvas-context|ENV_NO_BROWSER/i;

/** 耗时（ms）：只接受有限正数，其余（NaN / 负数 / undefined）规范化为 0（失败路径也过 schema）。 */
function elapsedMs(t0) {
  const d = performance.now() - t0;
  return Number.isFinite(d) && d > 0 ? Math.round(d) : 0;
}

function formatStamp(date) {
  const p = (n, w = 2) => String(n).padStart(w, '0');
  return `${date.getFullYear()}${p(date.getMonth() + 1)}${p(date.getDate())}-${p(date.getHours())}${p(date.getMinutes())}${p(date.getSeconds())}`;
}

function readJsonFile(file) {
  if (!fs.existsSync(file)) return { data: null, error: null, exists: false };
  try {
    const text = fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, '');
    return { data: JSON.parse(text), error: null, exists: true };
  } catch (e) {
    return { data: null, error: String((e && e.message) || e), exists: true };
  }
}

async function loadScenes() {
  if (!fs.existsSync(SCENES_INDEX)) return { scenes: [], missing: true };
  let mod;
  try {
    mod = await import(pathToFileURL(SCENES_INDEX).href);
  } catch (e) {
    throw new Error(`加载场景注册表失败（${rel(SCENES_INDEX)}）：${(e && e.stack) || e}`);
  }
  const raw = mod && (mod.default !== undefined ? mod.default : mod.scenes);
  if (!Array.isArray(raw)) {
    throw new Error('scripts/bench/scenes/index.mjs 默认导出必须是场景对象数组');
  }
  return { scenes: raw, missing: false };
}

function detectEnvUnavailable(res, errorText) {
  if (res && res.details && typeof res.details === 'object') {
    if (res.details.envUnavailable === true || res.details.noAdapter === true) return true;
  }
  return ENV_UNAVAILABLE_RE.test(String(errorText ?? ''));
}

function budgetKeysFor(entry) {
  const keys = [];
  const add = (k) => { if (typeof k === 'string' && k && !keys.includes(k)) keys.push(k); };
  add(entry.budgetKey);
  if (typeof entry.budgetKey === 'string' && entry.budgetKey.includes(':')) add(entry.budgetKey.split(':')[0]);
  add(entry.name);
  if (typeof entry.name === 'string' && entry.name.includes(':')) add(entry.name.split(':')[0]);
  return keys;
}

function resolveSceneConfig(scene, budgets, args, repeat) {
  const defaults = budgets && typeof budgets.defaults === 'object' ? budgets.defaults : {};
  const table = budgets && typeof budgets.scenes === 'object' ? budgets.scenes : {};
  const key = typeof scene.budgetKey === 'string' && scene.budgetKey ? scene.budgetKey : scene.name;
  const bcfg = table[key] && typeof table[key] === 'object' ? table[key] : {};
  const pick = (...vals) => vals.find((v) => Number.isInteger(v) && v >= 0);
  const warmupFrames = pick(args.warmup, bcfg.warmupFrames, defaults.warmupFrames, 120);
  const sampleFrames = pick(args.frames, bcfg.sampleFrames, defaults.sampleFrames, 300);
  return { warmupFrames, sampleFrames, repeat };
}

async function listScenes(scenes, opts) {
  const rows = [];
  for (const scene of scenes) {
    let req;
    try {
      req = await scene.requires();
    } catch (e) {
      req = { ok: false, reason: String((e && e.message) || e) };
    }
    const ready = !!(req && req.ok === true);
    rows.push({
      name: scene.name,
      budgetKey: typeof scene.budgetKey === 'string' && scene.budgetKey ? scene.budgetKey : scene.name,
      ready,
      reason: ready ? null : ((req && req.reason) || 'requires-failed'),
    });
  }
  if (opts.json) {
    console.log(JSON.stringify({ scenes: rows }, null, 2));
  } else {
    console.log(`场景列表（${rows.length}）:`);
    for (const r of rows) {
      const flag = r.ready ? 'ready' : 'skip ';
      console.log(`  [${flag}] ${r.name.padEnd(22)} budget=${r.budgetKey}${r.reason ? `  reason: ${r.reason}` : ''}`);
    }
  }
  return EXIT.OK;
}

/** 跑单个场景（requires → repeat 次 run → 聚合）。返回 entries（variants 展开后可能多条）。 */
async function runOneScene(scene, { budgets, args, repeat, runDir, log }) {
  const t0 = performance.now();
  const baseKey = typeof scene.budgetKey === 'string' && scene.budgetKey ? scene.budgetKey : scene.name;
  const config = resolveSceneConfig(scene, budgets, args, repeat);
  let req;
  try {
    req = await scene.requires();
  } catch (e) {
    req = { ok: false, reason: String((e && e.message) || e) };
  }
  if (!req || req.ok !== true) {
    const reason = String((req && req.reason) || 'requires-failed');
    const entry = emptySceneEntry(scene.name, { budgetKey: baseKey, config, skipped: true, skipReason: reason });
    entry.ok = true;
    entry.durationMs = 0;
    entry.cleanup = {
      chromeExited: true, chromeProcessesRemaining: 0, processScanSkipped: false, killErrors: [],
      viteExited: true, profileRemoved: true, note: 'scene skipped (no session started)', workDir: null, workDirRemoved: false,
    };
    log(`[bench] ${scene.name}: SKIP — ${reason}`);
    return { entries: [entry], skipped: true, skipReason: reason, envUnavailable: false };
  }

  const repeatDetails = [];
  let error = null;
  let failedDetails = null;
  let envUnavailable = false;
  for (let r = 0; r < repeat; r++) {
    const tag = repeat > 1 ? `#${r + 1}/${repeat}` : '';
    const ctx = {
      log: (line) => log(`[${scene.name}${tag}] ${line}`),
      runDir,
      repeat,
      warmup: config.warmupFrames,
      frames: config.sampleFrames,
      args,
      repoRoot: REPO,
      scene: scene.name,
      repeatIndex: r,
      // 便捷绑定：场景模块也可直接 `import { withBenchSession } from '../lib/session.mjs'`
      withBenchSession: (opts, fn) => withBenchSession(ctx, opts, fn),
    };
    let res;
    try {
      res = await scene.run(ctx);
    } catch (e) {
      res = { ok: false, error: String((e && e.stack) || e), details: {} };
    }
    if (res && res.ok === true) {
      repeatDetails.push(res.details && typeof res.details === 'object' ? res.details : {});
      log(`[bench] ${scene.name}${tag}: OK`);
    } else {
      error = (res && res.error) ? String(res.error) : 'scene returned ok:false';
      failedDetails = res && res.details && typeof res.details === 'object' ? res.details : null;
      envUnavailable = detectEnvUnavailable(res, error);
      log(`[bench] ${scene.name}${tag}: FAIL — ${error.split('\n')[0]}`);
      break;
    }
  }
  const durationMs = elapsedMs(t0);
  const entries = aggregateRepeats(scene.name, repeatDetails, { budgetKey: baseKey, config, durationMs });
  for (const entry of entries) {
    if (error) {
      entry.ok = false;
      entry.error = error;
    }
  }
  if (error && repeatDetails.length === 0 && failedDetails) {
    for (const entry of entries) {
      if (failedDetails.cleanup && typeof failedDetails.cleanup === 'object') entry.cleanup = failedDetails.cleanup;
      if (failedDetails.envUnavailable === true || failedDetails.noAdapter === true) entry.envUnavailable = true;
    }
  }
  return { entries, skipped: false, skipReason: null, envUnavailable };
}

function writeBaselines({ entries, env, force, log }) {
  if (!env.gpuFingerprint) {
    log('[bench] --write-baseline 跳过：未探到 GPU adapter 指纹（env.gpuFingerprint = null）');
    return { written: false, reason: 'no-gpu-fingerprint' };
  }
  const read = readJsonFile(BASELINES_FILE);
  if (read.error) throw new Error(`baselines.json 无法解析：${read.error}`);
  if (!env.adapter) {
    log(`[bench] 警告：未探到 adapter 信息，基线写入回退指纹段 ${env.gpuFingerprint}（跨机不可比，仅占位）`);
  }
  const existing = read.data && typeof read.data === 'object' && !Array.isArray(read.data) ? read.data : {};
  const fp = env.gpuFingerprint;
  const prevFp = !force && existing[fp] && typeof existing[fp] === 'object' && !Array.isArray(existing[fp]) ? existing[fp] : {};
  const nextFp = { ...prevFp };
  let count = 0;
  for (const entry of entries) {
    if (entry.skipped || entry.ok !== true) continue;
    nextFp[entry.budgetKey ?? entry.name] = buildBaselineEntry(entry);
    count++;
  }
  const next = { ...existing, [fp]: nextFp };
  const tmp = `${BASELINES_FILE}.tmp-${process.pid}`;
  fs.writeFileSync(tmp, JSON.stringify(next, null, 2) + '\n');
  fs.renameSync(tmp, BASELINES_FILE);
  log(`[bench] 基线已写入 ${rel(BASELINES_FILE)}（fingerprint ${fp}，${count} 场景）`);
  return { written: true, fingerprint: fp, scenes: count };
}

function writeOutputs(runDir, result) {
  const resultFile = path.join(runDir, 'result.json');
  fs.writeFileSync(resultFile, JSON.stringify(result, null, 2) + '\n');
  const reportFile = path.join(runDir, 'report.md');
  fs.writeFileSync(reportFile, renderReport(result));
  return { resultFile, reportFile };
}

/**
 * `--compare <prev result.json>`：读上次结果 → 逐场景关键指标 delta（写进 result.compare 与 report.md）。
 * 仅信息展示：读失败 / JSON 非法 / 不是 bench result → 记 warning 日志 + compare.error，不抛、不影响退出码。
 */
function buildCompare(file, entries, log) {
  const read = readJsonFile(path.resolve(file));
  if (!read.exists) {
    log(`[bench] --compare 忽略：文件不存在 ${file}（仅信息展示，不影响预算/退出码）`);
    return { file, error: `file not found: ${file}` };
  }
  if (read.error) {
    log(`[bench] --compare 忽略：JSON 解析失败 ${file}: ${read.error}`);
    return { file, error: `invalid JSON: ${read.error}` };
  }
  if (!read.data || typeof read.data !== 'object' || !Array.isArray(read.data.scenes)) {
    log(`[bench] --compare 忽略：不是 bench result.json（缺 scenes 数组）${file}`);
    return { file, error: 'not a bench result.json (missing scenes array)' };
  }
  log(`[bench] --compare: 对比上次 ${file}（prev runId=${read.data.runId ?? 'unknown'}，仅信息展示）`);
  return buildCompareSummary(entries, read.data, { file });
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log(HELP_TEXT);
    return EXIT.OK;
  }

  const budgetsRead = readJsonFile(BUDGETS_FILE);
  if (budgetsRead.error) throw new Error(`budgets.json 无法解析：${budgetsRead.error}`);
  const budgets = budgetsRead.data && typeof budgetsRead.data === 'object' ? budgetsRead.data : {};

  const loaded = await loadScenes();
  const registry = validateSceneRegistry(loaded.scenes, budgets, { requireBudget: false });
  if (!registry.ok) throw new Error(`场景注册表非法：\n  ${registry.errors.join('\n  ')}`);
  if (args.list) return listScenes(loaded.scenes, args);

  if (loaded.scenes.length === 0) {
    throw new UsageError(`没有可用场景：${rel(SCENES_INDEX)} ${loaded.missing ? '不存在' : '为空'}（可先运行 npm run bench:list 检查）`);
  }
  // 真实注册表必须每个场景都在 budgets.json 登记（缺段直接报错，避免预算门禁静默漏判）
  const budgetRegistry = validateSceneRegistry(loaded.scenes, budgets, { requireBudget: true });
  if (!budgetRegistry.ok) {
    throw new Error(`场景未全部登记在 budgets.json：\n  ${budgetRegistry.errors.join('\n  ')}`);
  }
  let selected = loaded.scenes;
  if (args.scene) {
    const byName = new Map(loaded.scenes.map((s) => [s.name, s]));
    const unknown = args.scene.filter((n) => !byName.has(n));
    if (unknown.length > 0) {
      throw new UsageError(`未知场景：${unknown.join(', ')}（可用：${loaded.scenes.map((s) => s.name).join(', ')}）`);
    }
    selected = args.scene.map((n) => byName.get(n));
  }

  const defaults = budgets && typeof budgets.defaults === 'object' ? budgets.defaults : {};
  const repeat = args.repeat ?? (Number.isInteger(defaults.repeat) && defaults.repeat >= 1 ? defaults.repeat : 1);
  if (args.writeBaseline && repeat < 3 && !args.force) {
    throw new UsageError(`--write-baseline 需要 --repeat >= 3（当前 ${repeat}），或显式加 --force`);
  }
  if (args.requireBaseline && !args.check) {
    // 仅提示：--require-baseline 只在 --check 的回归判定里生效
    process.stderr.write('[bench] 提示：--require-baseline 只在 --check 模式下生效\n');
  }

  const startedAtMs = Date.now();
  const startedPerf = performance.now();
  const date = new Date(startedAtMs);
  const runId = formatStamp(date);
  const runDir = args.out ? path.resolve(args.out) : path.join(DEFAULT_RUN_ROOT, runId);
  fs.mkdirSync(runDir, { recursive: true });
  const log = (line) => {
    const text = String(line);
    if (args.json) process.stderr.write(`${text}\n`);
    else process.stdout.write(`${text}\n`);
  };
  log(`[bench] runId=${runId} runDir=${rel(runDir)} scenes=${selected.map((s) => s.name).join(',')} repeat=${repeat} check=${args.check}`);
  if (args.keep) log('[bench] --keep：成功场景的临时工作目录（<runDir>/<scene>/）也将保留，不自动删除');

  resetSessionEnv();
  const baselinesRead = readJsonFile(BASELINES_FILE);
  if (baselinesRead.error) throw new Error(`baselines.json 无法解析：${baselinesRead.error}`);
  const baselines = baselinesRead.data && typeof baselinesRead.data === 'object' && !Array.isArray(baselinesRead.data)
    ? baselinesRead.data : {};

  // 环境预检：找不到浏览器 → 退出码 3（不跑场景、仍落盘一份失败 result）。
  let browserError = null;
  try {
    findBrowser();
  } catch (e) {
    browserError = e;
  }
  if (browserError) {
    const env = buildEnv({}, { repoRoot: REPO });
    const result = {
      schemaVersion: SCHEMA_VERSION,
      runId,
      startedAt: date.toISOString(),
      durationMs: elapsedMs(startedPerf),
      git: gitInfo(REPO),
      env,
      scenes: [],
      comparisons: [],
      check: {
        ok: false, sceneFailures: 0, budgetFailures: 0, skipped: 0,
        warnings: [`environment-unavailable:${String((browserError && browserError.message) || browserError)}`],
      },
    };
    const { resultFile, reportFile } = writeOutputs(runDir, result);
    log(`[bench] 环境不可用：${result.check.warnings[0]}`);
    log(`[bench] result → ${rel(resultFile)}`);
    log(`[bench] report → ${rel(reportFile)}`);
    if (args.json) console.log(JSON.stringify(result, null, 2));
    return EXIT.ENV;
  }

  const allEntries = [];
  const extraWarnings = [];
  let envUnavailableAny = false;
  let okSceneCount = 0;
  let executedCount = 0;

  for (const scene of selected) {
    const out = await runOneScene(scene, { budgets, args, repeat, runDir, log });
    if (out.envUnavailable) envUnavailableAny = true;
    if (out.skipped) {
      extraWarnings.push(`skipped:${scene.name}:${out.skipReason}`);
    } else {
      executedCount++;
      if (out.entries.some((e) => e.ok === true)) okSceneCount++;
    }
    allEntries.push(...out.entries);
  }

  // 环境（gpuFingerprint 由会话里探到的 adapter / 浏览器 / 视口决定）+ 预算判定
  const env = buildEnv(getSessionEnv() || {}, { repoRoot: REPO });
  log(`[bench] env: fingerprint=${env.gpuFingerprint ?? 'null'} browser=${env.browser ?? 'null'} vite=${env.vite ?? 'null'}`);

  for (const entry of allEntries) {
    const { budget } = evaluateSceneBudget(entry, {
      budgets,
      baselines,
      gpuFingerprint: env.gpuFingerprint,
      check: args.check,
      requireBaseline: args.requireBaseline,
      keys: budgetKeysFor(entry),
      baselineKeys: [entry.budgetKey, entry.name].filter((k) => typeof k === 'string' && k),
    });
    entry.budget = budget;
    const flag = entry.skipped ? 'SKIP' : entry.budget.verdict === 'fail' ? 'FAIL' : (entry.ok ? 'PASS' : 'FAIL');
    log(`[bench] ${entry.name}: ${flag} budget=${budget.verdict}${entry.budget.checks.some((c) => c.verdict === 'fail')
      ? ` fails=${entry.budget.checks.filter((c) => c.verdict === 'fail').map((c) => c.metric).join(',')}` : ''}`);
  }

  let baselineWrite = null;
  if (args.writeBaseline) {
    baselineWrite = writeBaselines({ entries: allEntries, env, force: args.force, log });
  }

  const check = summarizeCheck(allEntries, extraWarnings);
  const result = {
    schemaVersion: SCHEMA_VERSION,
    runId,
    startedAt: date.toISOString(),
    durationMs: elapsedMs(startedPerf),
    git: gitInfo(REPO),
    env,
    scenes: allEntries,
    comparisons: [],
    check,
  };
  if (args.writeBaseline) result.baselineWrite = baselineWrite;
  if (args.compare) result.compare = buildCompare(args.compare, allEntries, log);
  const validation = validateResult(result);
  if (!validation.ok) {
    for (const err of validation.errors.slice(0, 20)) log(`[bench] schema 校验失败：${err}`);
  }
  const { resultFile, reportFile } = writeOutputs(runDir, result);

  // 退出码：环境不可用(3) 优先；schema 校验失败不把「场景失败」升级成 2——
  // 有场景结果仍为 1，仅零场景结果 + schema 校验失败才视为内部异常 2。
  const code = computeExitCode({
    envUnavailable: envUnavailableAny,
    okSceneCount,
    sceneCount: allEntries.length,
    checkOk: check.ok,
    validationOk: validation.ok,
  });

  if (args.json) {
    console.log(JSON.stringify(result, null, 2));
  } else {
    log(`[bench] check.ok=${check.ok} scenes=${allEntries.length}（executed ${executedCount}）sceneFailures=${check.sceneFailures} budgetFailures=${check.budgetFailures} warnings=${check.warnings.length}`);
    for (const w of check.warnings) log(`[bench] warning: ${w}`);
    log(`[bench] result → ${rel(resultFile)}`);
    log(`[bench] report → ${rel(reportFile)}`);
  }
  if (code === EXIT.ENV) log('[bench] 环境不可用：无 WebGPU adapter / 浏览器（退出码 3）');
  return code;
}

main().then((code) => {
  process.exit(code);
}).catch((e) => {
  if (e instanceof UsageError) console.error(`[bench] ${e.message}`);
  else console.error('[bench] 顶层异常:', (e && e.stack) || e);
  process.exit(EXIT.USAGE);
});
