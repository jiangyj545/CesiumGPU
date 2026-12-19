#!/usr/bin/env node
/**
 * run.mjs — CesiumGPU e2e 套件入口：串行跑真机（Chrome + WebGPU）场景。
 *
 * 用法：node scripts/e2e/run.mjs [--list] [--only a,b] [--json]
 *   --list  只列场景（含 requires() 判定），退出码 0
 *   --only  逗号分隔场景名单，只跑这些；未知场景名 → 退出码 2
 *   --json  stdout 只输出最终 result JSON（过程日志走 stderr）
 *
 * 统一结果格式 { ok, startedAt, durationMs, scenarios: [{ name, ok, skipped, durationMs, details, error }] }
 * 落盘 .omc/tmp/e2e/<时间戳>/result.json；任一场景失败退出码 1，内部异常 2，--list 退出码 0。
 */
import fs from 'node:fs';
import path from 'node:path';
import { REPO, rel } from './harness.mjs';

import diagRoundtrip from './scenarios/diag-roundtrip.mjs';
import sceneReady from './scenarios/scene-ready.mjs';
import diagnosticsZero from './scenarios/diagnostics-zero-after-destroy.mjs';
import libConsumer from './scenarios/lib-consumer.mjs';
import noWebgpuFallback from './scenarios/no-webgpu-fallback.mjs';
import pbrSmoke from './scenarios/pbr-smoke.mjs';
import deviceLostRecover from './scenarios/device-lost-recover.mjs';

const SCENARIOS = [diagRoundtrip, sceneReady, diagnosticsZero, libConsumer, noWebgpuFallback, pbrSmoke, deviceLostRecover];

const USAGE = [
  '用法：node scripts/e2e/run.mjs [--list] [--only a,b] [--json]',
  '  --list        只列场景（含 requires() 判定），退出码 0',
  '  --only a,b    逗号分隔场景名单，只跑这些（未知名字退出码 2）',
  '  --json        stdout 只输出最终 result JSON（过程日志走 stderr）',
  '',
  '场景：',
  ...SCENARIOS.map((s) => `  ${s.name}`),
].join('\n');

class UsageError extends Error {}

function parseArgs(argv) {
  const opts = { list: false, json: false, only: null, help: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--list') opts.list = true;
    else if (arg === '--json') opts.json = true;
    else if (arg === '--help' || arg === '-h') opts.help = true;
    else if (arg === '--only') opts.only = argv[++i] || '';
    else if (arg.startsWith('--only=')) opts.only = arg.slice('--only='.length);
    else throw new UsageError(`未知参数：${arg}`);
  }
  return opts;
}

/** 单场景执行：requires → run → 计时与捕获。 */
async function runScenario(scenario, ctx) {
  const entry = { name: scenario.name, ok: false, skipped: false, durationMs: 0, details: {}, error: null };
  const t0 = Date.now();
  try {
    const req = scenario.requires();
    if (!req || req.ok !== true) {
      entry.skipped = true;
      entry.ok = true;
      entry.details = { reason: (req && req.reason) || '前置条件不满足' };
    } else {
      const out = await scenario.run(ctx);
      entry.ok = !!(out && out.ok === true);
      entry.details = (out && out.details) || {};
      entry.error = (out && out.error) || null;
    }
  } catch (e) {
    entry.ok = false;
    entry.error = String((e && e.stack) || e);
  }
  entry.durationMs = Date.now() - t0;
  return entry;
}

function stamp() {
  return new Date().toISOString().replace(/[-:.]/g, '');
}

async function main() {
  const t0 = Date.now();
  let opts = null;
  try {
    opts = parseArgs(process.argv.slice(2));
  } catch (e) {
    console.error(`[e2e] ${(e && e.message) || e}\n${USAGE}`);
    process.exit(2);
    return;
  }
  if (opts.help) { console.log(USAGE); process.exit(0); return; }

  if (opts.list) {
    for (const s of SCENARIOS) {
      let req = null;
      try { req = s.requires(); } catch (e) {
        console.log(`${s.name}  [error] requires() 抛错：${(e && e.message) || e}`);
        continue;
      }
      const status = req && req.ok === true ? 'ready' : 'skip';
      console.log(`${s.name}  [${status}]  ${(req && req.reason) || ''}`);
    }
    process.exit(0);
    return;
  }

  let selected = SCENARIOS;
  if (opts.only !== null) {
    const names = opts.only.split(',').map((s) => s.trim()).filter(Boolean);
    const unknown = names.filter((n) => !SCENARIOS.some((s) => s.name === n));
    if (names.length === 0 || unknown.length > 0) {
      console.error(`[e2e] --only 名单无效：${JSON.stringify(opts.only)}（可用：${SCENARIOS.map((s) => s.name).join(', ')}）`);
      process.exit(2);
      return;
    }
    const set = new Set(names);
    selected = SCENARIOS.filter((s) => set.has(s.name));
  }

  const runDir = path.join(REPO, '.omc', 'tmp', 'e2e', stamp());
  fs.mkdirSync(runDir, { recursive: true });
  const ctx = { runDir, log: (line) => process.stderr.write(`${line}\n`) };
  const result = {
    ok: true,
    startedAt: new Date(t0).toISOString(),
    durationMs: 0,
    node: process.version,
    scenarios: [],
  };

  for (const scenario of selected) {
    const entry = await runScenario(scenario, ctx);
    result.scenarios.push(entry);
    if (!entry.ok && !entry.skipped) result.ok = false;
    const flag = entry.skipped ? 'SKIP' : entry.ok ? 'PASS' : 'FAIL';
    ctx.log(`[e2e] ${entry.name}: ${flag} (${entry.durationMs}ms)${entry.error ? ` — ${String(entry.error).split('\n')[0]}` : ''}`);
  }

  result.durationMs = Date.now() - t0;
  const resultFile = path.join(runDir, 'result.json');
  fs.writeFileSync(resultFile, JSON.stringify(result, null, 2));
  if (opts.json) {
    console.log(JSON.stringify(result));
  } else {
    console.log(`[e2e] ok=${result.ok} scenarios=${result.scenarios.length} durationMs=${result.durationMs}`);
    for (const s of result.scenarios) {
      const flag = s.skipped ? 'SKIP' : s.ok ? 'PASS' : 'FAIL';
      console.log(`  ${flag}  ${s.name}  (${s.durationMs}ms)${s.skipped && s.details && s.details.reason ? `  ${s.details.reason}` : ''}`);
    }
    console.log(`[e2e] result → ${rel(resultFile)}`);
  }
  process.exit(result.ok ? 0 : 1);
}

main().catch((e) => {
  console.error('[e2e] 顶层异常:', (e && e.stack) || e);
  process.exit(2);
});

