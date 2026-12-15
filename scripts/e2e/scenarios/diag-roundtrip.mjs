/**
 * 场景 diag-roundtrip — 薄封装既有 scripts/diag-roundtrip.mjs（真机 3 轮 Viewer 建毁 + 诊断归零）。
 *
 * 判定：子脚本退出码 0（未超时）且其 result.json（本次新写）ok === true，
 * 3 轮全 ok、pageErrors / cdpErrors 为空。子脚本自己管 vite / Chrome / 清理，这里只 spawn。
 */
import path from 'node:path';
import { REPO, runChildScript, readFreshJson, rel } from '../harness.mjs';

const RESULT_FILE = path.join(REPO, '.omc', 'tmp', 'diag-roundtrip', 'result.json');

export default {
  name: 'diag-roundtrip',
  requires() { return { ok: true, reason: '' }; },
  async run(ctx) {
    const startedMs = Date.now();
    const run = await runChildScript('scripts/diag-roundtrip.mjs', { timeoutMs: 600000 });
    ctx.log(`[diag-roundtrip] 子脚本退出码=${run.exitCode} 耗时=${run.durationMs}ms${run.timedOut ? '（超时）' : ''}`);
    const { json, error: readError } = readFreshJson(RESULT_FILE, startedMs);
    const rounds = json && Array.isArray(json.rounds) ? json.rounds : null;
    const checks = {
      exitCodeZero: run.exitCode === 0 && !run.timedOut,
      resultParsed: json !== null,
      resultOk: json !== null && json.ok === true,
      rounds: Array.isArray(rounds) && rounds.length === 3 && rounds.every((r) => r.ok === true),
      pageErrors: json !== null && Array.isArray(json.pageErrors) && json.pageErrors.length === 0,
      cdpErrors: json !== null && Array.isArray(json.cdpErrors) && json.cdpErrors.length === 0,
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
        fatal: json ? json.fatal : null,
        rounds: rounds ? rounds.map((r) => ({ round: r.round, ok: r.ok, failures: r.failures })) : null,
        cleanup: json ? json.cleanup : null,
        stdoutTail: run.stdout.slice(-2000),
        stderrTail: run.stderr.slice(-2000),
      },
    };
  },
};
