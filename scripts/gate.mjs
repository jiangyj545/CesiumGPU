#!/usr/bin/env node
/**
 * gate.mjs —— 本地一键门禁：真 tsc + eslint + vitest 全量（Windows 上可把 vitest 钉在 P 核）。
 *
 * 为什么要有它（2026-12-07）：
 * - 仓库的 `npm run typecheck` / `npm run build` 走的是 `node_modules/.bin/tsc`——本机那是 Bun 装的
 *   `tsc.bunx` / 假包，打印一段横幅后退出码 0（假绿）；真编译要用 `node node_modules/typescript/bin/tsc`。
 * - `.github/workflows/ci.yml` 是 GitHub Actions 配置，远端在 gitee 不会触发；`npm ci` 与 bun.lock 环境也冲突。
 * - `tests/effects/sphFluid.spec.ts` 的 8000 粒子计时用例（中位 < 40 ms）在混合架构 CPU（i7-14700KF：
 *   8 P 核 + 12 E 核）忙时会被调度到 E 核而假超时（实测 100–2600 ms）；把 vitest 钉在 P 核就稳定
 *   （同一棵树 23 s 全绿）。
 *
 * 用法：node scripts/gate.mjs [--no-pin] [--affinity <hex>] [--skip-lint] [--skip-test] [--skip-tsc] [--skip-imports] [--skip-docs] [--skip-api-surface] [--skip-api-docs]
 *   --no-pin        不钉核（非 Windows 自动不钉）
 *   --affinity <hex> 自定义亲和掩码（缺省：Windows 且逻辑处理器 ≥ 24 时用 0xFFFF = 前 16 个逻辑核）
 *   --skip-imports      跳过依赖边界检查（阻断步骤）
 *   --skip-docs         跳过文档一致性检查（非阻断步骤）
 *   --skip-api-surface  跳过导出面变更报告（非阻断步骤，见下）
 *   --skip-api-docs     跳过 API 文档校验（阻断步骤：坏 {@link} 等 validation 警告 → typedoc 退出码 4）
 * 七步：真 tsc、eslint、import-boundaries（阻断）、docs-check（非阻断）、api-surface 报告（非阻断）、api-docs/typedoc 校验（阻断）、vitest 全量。
 * 退出码：五个阻断步全过 0，否则 1。日志落在 .omc/tmp/gate/（仓库内被 git 忽略的临时目录）。
 */
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const LOG_DIR = path.join(ROOT, '.omc', 'tmp', 'gate');
fs.mkdirSync(LOG_DIR, { recursive: true });

const args = process.argv.slice(2);
const has = (flag) => args.includes(flag);
const opt = (name) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : undefined; };

const TSC = path.join(ROOT, 'node_modules', 'typescript', 'bin', 'tsc');
const ESLINT = path.join(ROOT, 'node_modules', 'eslint', 'bin', 'eslint.js');
const TYPEDOC = path.join(ROOT, 'node_modules', 'typedoc', 'bin', 'typedoc');
const isWin = process.platform === 'win32';
const lp = os.cpus().length;
const pin = isWin && !has('--no-pin');
const affinity = opt('--affinity') ?? (lp >= 24 ? 'FFFF' : 'FF');

const results = [];
const stamp = new Date().toISOString().replace(/[:.]/g, '-');

function step(name, run) {
  const t0 = Date.now();
  process.stdout.write(`\n▶ ${name}\n`);
  let code;
  try { code = run(); } catch (err) { code = 1; process.stdout.write(`  异常：${err && err.message}\n`); }
  const sec = ((Date.now() - t0) / 1000).toFixed(1);
  results.push({ name, code, sec });
  process.stdout.write(`  ${code === 0 ? '通过' : '失败'}（${sec} s）\n`);
  return code;
}

function tail(file, lines = 12) {
  if (!fs.existsSync(file)) return;
  const text = fs.readFileSync(file, 'utf8').trimEnd().split('\n');
  process.stdout.write(text.slice(-lines).map((l) => `  | ${l}`).join('\n') + '\n');
}

// ── 1. tsc（真编译器；绝不用 npx tsc）────────────────────────────────────────
if (!has('--skip-tsc')) {
  step('tsc --noEmit（node node_modules/typescript/bin/tsc）', () => {
    if (!fs.existsSync(TSC)) throw new Error(`找不到 ${TSC}`);
    const log = path.join(LOG_DIR, `tsc-${stamp}.log`);
    const r = spawnSync(process.execPath, [TSC, '--noEmit', '-p', path.join(ROOT, 'tsconfig.json')], { cwd: ROOT, encoding: 'utf8' });
    fs.writeFileSync(log, (r.stdout ?? '') + (r.stderr ?? ''));
    const out = ((r.stdout ?? '') + (r.stderr ?? '')).trim();
    if (out) tail(log, 20);
    // 真编译器不会打「This is not the tsc command」横幅；见到横幅即判假绿
    if (/not the tsc command/i.test(out)) { process.stdout.write('  检测到假 tsc 横幅：node_modules/.bin 里的 tsc 不是 TypeScript，改用 node 路径\n'); return 1; }
    return r.status ?? 1;
  });
}

// ── 2. eslint ─────────────────────────────────────────────────────────────────
if (!has('--skip-lint')) {
  step('eslint src --ext .ts', () => {
    if (!fs.existsSync(ESLINT)) throw new Error(`找不到 ${ESLINT}`);
    const log = path.join(LOG_DIR, `lint-${stamp}.log`);
    const r = spawnSync(process.execPath, [ESLINT, 'src', '--ext', '.ts'], { cwd: ROOT, encoding: 'utf8' });
    fs.writeFileSync(log, (r.stdout ?? '') + (r.stderr ?? ''));
    tail(log, 16);
    return r.status ?? 1;
  });
}

// ── 2.2 import-boundaries 依赖边界（阻断：违规 / 无法解析 / 脚本缺失即失败）───
if (!has('--skip-imports')) {
  step('import-boundaries（scripts/check-imports.mjs）', () => {
    const script = path.join(ROOT, 'scripts', 'check-imports.mjs');
    if (!fs.existsSync(script)) throw new Error(`找不到 ${script}`);
    const log = path.join(LOG_DIR, `imports-${stamp}.log`);
    const r = spawnSync(process.execPath, [script], { cwd: ROOT, encoding: 'utf8' });
    fs.writeFileSync(log, (r.stdout ?? '') + (r.stderr ?? ''));
    tail(log, 20);
    if (r.error) throw r.error;
    return r.status ?? 1;
  });
}

// ── 2.4 docs-check 文档一致性（非阻断：文档漂移只提示；工具自身崩溃/缺失不掩盖）
if (!has('--skip-docs')) {
  step('docs-check（非阻断）', () => {
    const script = path.join(ROOT, 'scripts', 'docs-check.mjs');
    if (!fs.existsSync(script)) {
      process.stdout.write(`  警告：找不到 ${script}（可用 --skip-docs 跳过）\n`);
      return 1;
    }
    const log = path.join(LOG_DIR, `docs-check-${stamp}.log`);
    const r = spawnSync(process.execPath, [script], { cwd: ROOT, encoding: 'utf8' });
    const lines = ((r.stdout ?? '') + (r.stderr ?? '')).trimEnd().split('\n');
    fs.writeFileSync(log, lines.join('\n') + '\n');
    const show = lines.length <= 40 ? lines : [...lines.slice(0, 16), `  …（中间 ${lines.length - 24} 行省略，完整输出见 ${log}）`, ...lines.slice(-8)];
    if (show.length) process.stdout.write(show.map((l) => `  | ${l}`).join('\n') + '\n');
    if (r.error) throw r.error;
    // docs-check 非 strict 下文档漂移仍退 0；非 0（如退出码 2）代表脚本自身异常/参数错误，不吞成通过
    if (r.status !== 0) {
      process.stdout.write(`  docs-check 工具异常退出（code=${r.status}），完整日志见 ${log}\n`);
      return r.status ?? 1;
    }
    return 0;
  });
}

// ── 2.5 api-surface 导出面变更报告（非阻断：只打印，不影响退出码）────────────
// 基线由 `npm run api:snapshot` 生成；不存在时静默跳过。
if (!has('--skip-api-surface')) {
  const baseline = path.join(ROOT, 'scripts', 'api-surface', 'baseline.json');
  if (fs.existsSync(baseline)) {
    step('api-surface report（非阻断）', () => {
      const log = path.join(LOG_DIR, `api-surface-${stamp}.log`);
      const r = spawnSync(process.execPath, [path.join(ROOT, 'scripts', 'api-surface', 'snapshot.mjs'), 'report', '--baseline', baseline], { cwd: ROOT, encoding: 'utf8' });
      const lines = ((r.stdout ?? '') + (r.stderr ?? '')).trimEnd().split('\n');
      fs.writeFileSync(log, lines.join('\n') + '\n');
      // 变更很多时也不能把 Added / Removed 分组标题截掉：短输出全打，长输出打「头 + 省略行数 + 尾」
      const show = lines.length <= 40 ? lines : [...lines.slice(0, 16), `  …（中间 ${lines.length - 24} 行省略，完整输出见 ${log}）`, ...lines.slice(-8)];
      if (show.length) process.stdout.write(show.map((l) => `  | ${l}`).join('\n') + '\n');
      return 0; // 非阻断：导出面变化只提示，不判失败
    });
  }
}

// ── 2.6 api-docs（typedoc 校验；阻断：坏 {@link} 等 validation 警告使 typedoc 退出码 4）──
// 普通警告（缺注释 / 未知 block tag / rewrittenLink 等）不升 error：typedoc.json 里
// treatValidationWarningsAsErrors=true、treatWarningsAsErrors=false。会写 docs/api/（gitignored）。
if (!has('--skip-api-docs')) {
  step('api-docs（typedoc 校验，阻断：validation 警告以退出码 4 失败）', () => {
    if (!fs.existsSync(TYPEDOC)) throw new Error(`找不到 ${TYPEDOC}（先 npm install）`);
    const log = path.join(LOG_DIR, `api-docs-${stamp}.log`);
    const r = spawnSync(process.execPath, [TYPEDOC], { cwd: ROOT, encoding: 'utf8' });
    fs.writeFileSync(log, (r.stdout ?? '') + (r.stderr ?? ''));
    tail(log, 8);
    if (r.error) throw r.error;
    return r.status ?? 1;
  });
}

// ── 3. vitest 全量 ────────────────────────────────────────────────────────────
if (!has('--skip-test')) {
  step(pin ? `vitest run（钉在 P 核，亲和掩码 0x${affinity}）` : 'vitest run（不钉核）', () => {
    const log = path.join(LOG_DIR, `vitest-${stamp}.log`);
    const errLog = path.join(LOG_DIR, `vitest-${stamp}.err`);
    if (!pin) {
      const r = spawnSync(process.execPath, [path.join(ROOT, 'node_modules', 'vitest', 'vitest.mjs'), 'run'], { cwd: ROOT, encoding: 'utf8' });
      fs.writeFileSync(log, (r.stdout ?? '') + (r.stderr ?? ''));
      tail(log, 8);
      return r.status ?? 1;
    }
    // Windows：经 PowerShell Start-Process 起 npx，再给它设亲和掩码（子进程继承）。
    const npx = path.join(path.dirname(process.execPath), 'npx.cmd');
    const ps1 = path.join(LOG_DIR, 'vitest-pinned.ps1');
    fs.writeFileSync(ps1, [
      'param([string]$Npx, [string]$Out, [string]$Err, [string]$Mask)',
      '$p = Start-Process -FilePath $Npx -ArgumentList "vitest","run" -NoNewWindow -PassThru -RedirectStandardOutput $Out -RedirectStandardError $Err',
      '$null = $p.Handle   # 先缓存句柄，否则 ExitCode 读到空',
      'try { $p.ProcessorAffinity = [IntPtr][Convert]::ToInt64($Mask, 16) } catch { Write-Host ("affinity set failed: " + $_.Exception.Message) }',
      '$p.WaitForExit()',
      'exit $p.ExitCode',
    ].join('\n'), 'utf8');
    const psArgs = ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ps1, '-Npx', fs.existsSync(npx) ? npx : 'npx.cmd', '-Out', log, '-Err', errLog, '-Mask', affinity];
    const r = spawnSync('powershell.exe', psArgs, { cwd: ROOT, encoding: 'utf8' });
    if ((r.stdout ?? '').trim()) process.stdout.write(`  | ${r.stdout.trim()}\n`);
    tail(log, 8);
    return r.status ?? 1;
  });
}

// ── 汇总 ──────────────────────────────────────────────────────────────────────
const failed = results.filter((r) => r.code !== 0);
process.stdout.write('\n' + results.map((r) => `${r.code === 0 ? '✔' : '✘'} ${r.name}  ${r.sec} s`).join('\n') + '\n');
process.stdout.write(`日志：${LOG_DIR}\n`);
process.exit(failed.length === 0 && results.length > 0 ? 0 : 1);
