/**
 * 场景 lib-consumer — spawn 既有 scripts/smoke-lib-consumer.mjs（dist-lib 打包产物消费者视角冒烟）。
 *
 * 前置：dist-lib/ 存在（先 npm run build:lib）；不存在则 skipped: true 并写明原因，不算失败。
 * 判定：子脚本退出码 0（未超时）且其 result.json（本次新写）pass === true。
 */
import fs from 'node:fs';
import path from 'node:path';
import { REPO, runChildScript, readFreshJson, rel } from '../harness.mjs';

const DIST_LIB = path.join(REPO, 'dist-lib');
const RESULT_FILE = path.join(REPO, '.omc', 'tmp', 'consumer-smoke', 'result.json');

export default {
  name: 'lib-consumer',
  requires() {
    if (!fs.existsSync(DIST_LIB)) {
      return { ok: false, reason: '未找到 dist-lib/（先运行 npm run build:lib）' };
    }
    return { ok: true, reason: '' };
  },
  async run(ctx) {
    const startedMs = Date.now();
    const run = await runChildScript('scripts/smoke-lib-consumer.mjs', { timeoutMs: 900000 });
    ctx.log(`[lib-consumer] 子脚本退出码=${run.exitCode} 耗时=${run.durationMs}ms${run.timedOut ? '（超时）' : ''}`);
    const { json, error: readError } = readFreshJson(RESULT_FILE, startedMs);
    const checks = {
      exitCodeZero: run.exitCode === 0 && !run.timedOut,
      resultParsed: json !== null,
      resultPass: json !== null && json.pass === true,
    };
    const failed = Object.keys(checks).filter((k) => checks[k] !== true);
    let error = null;
    if (failed.length > 0) {
      const extra = readError || (json && json.fatal) || '';
      error = `检查失败：${failed.join(', ')}${extra ? `；${String(extra).split('\n')[0]}` : ''}`;
    }
    return {
      ok: failed.length === 0,
      error,
      details: {
        exitCode: run.exitCode,
        timedOut: run.timedOut,
        durationMs: run.durationMs,
        resultFile: rel(RESULT_FILE),
        checks,
        smokeChecks: json ? json.checks : null,
        fatal: json ? json.fatal : null,
        cleanup: json ? json.cleanup : null,
        stdoutTail: run.stdout.slice(-2000),
        stderrTail: run.stderr.slice(-2000),
      },
    };
  },
};
