#!/usr/bin/env node
/**
 * snapshot.mjs —— 导出面快照 / 变更报告 CLI（只报告，不拦截）。
 *
 * 用法：
 *   node scripts/api-surface/snapshot.mjs snapshot --out <file> [--entry <ts>] [--tsconfig <path>]
 *   node scripts/api-surface/snapshot.mjs report --baseline <file> [--entry <ts>] [--tsconfig <path>] [--strict]
 *
 * - 默认入口 src/index.ts（相对仓库根）。
 * - report 默认退出码 0（只报告）；--strict 时存在 removed 才退出 1，供以后启用。
 */
import { collectSurface, diffExports, formatReport, loadSnapshot, writeSnapshot } from './lib.mjs';

const USAGE = `用法：
  node scripts/api-surface/snapshot.mjs snapshot --out <file> [--entry <ts>] [--tsconfig <path>]
  node scripts/api-surface/snapshot.mjs report --baseline <file> [--entry <ts>] [--tsconfig <path>] [--strict]

  --entry     解析入口，默认 src/index.ts
  --tsconfig  显式 tsconfig；缺省从入口目录向上查找
  --out       快照输出路径（snapshot）
  --baseline  基线快照路径（report）
  --strict    report 时有 removed 退出 1（默认只报告，始终 0）`;

function parseFlags(argv) {
  const flags = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith('--')) {
      flags._.push(arg);
      continue;
    }
    const key = arg.slice(2);
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) {
      flags[key] = true;
    } else {
      flags[key] = next;
      i++;
    }
  }
  return flags;
}

function fail(message) {
  process.stderr.write(`✖ ${message}\n\n${USAGE}\n`);
  process.exit(2);
}

function collectFromFlags(flags) {
  return collectSurface({
    entry: typeof flags.entry === 'string' ? flags.entry : undefined,
    tsconfig: typeof flags.tsconfig === 'string' ? flags.tsconfig : undefined,
  });
}

function warnUnknown(snapshot) {
  if (!snapshot.unknown || snapshot.unknown.length === 0) return;
  process.stderr.write(`⚠ ${snapshot.unknown.length} 个符号无法完全解析（已记入 unknown）：\n`);
  for (const item of snapshot.unknown) {
    process.stderr.write(`  ? ${item.name}${item.kind ? ` [${item.kind}]` : ''} — ${item.reason}\n`);
  }
}

const [command, ...rest] = process.argv.slice(2);

if (command === 'snapshot') {
  try {
    const flags = parseFlags(rest);
    if (typeof flags.out !== 'string') fail('snapshot 需要 --out <file>');
    const snapshot = collectFromFlags(flags);
    const out = writeSnapshot(snapshot, flags.out);
    warnUnknown(snapshot);
    process.stdout.write(
      `✔ 快照已写入 ${out}（${snapshot.exportCount} 个导出，unknown ${snapshot.unknown.length}，TypeScript ${snapshot.tsVersion}）\n`,
    );
  } catch (err) {
    fail(err && err.message ? err.message : String(err));
  }
} else if (command === 'report') {
  try {
    const flags = parseFlags(rest);
    if (typeof flags.baseline !== 'string') fail('report 需要 --baseline <file>');
    const baseline = loadSnapshot(flags.baseline);
    const current = collectFromFlags(flags);
    const diff = diffExports(baseline.exports, current.exports);
    const text = formatReport(diff, {
      baselineLabel: flags.baseline,
      currentLabel: current.entry,
      baselineTotal: baseline.exports.length,
      currentTotal: current.exports.length,
      unknownTotal: current.unknown.length,
      unknownNames: current.unknown.map((u) => u.name),
    });
    process.stdout.write(text);
    warnUnknown(current);
    if (diff.removed.length > 0) {
      if (flags.strict) {
        process.stderr.write(`✖ --strict：检测到 ${diff.removed.length} 个导出被移除\n`);
        process.exit(1);
      }
      process.stderr.write(`ℹ 检测到 ${diff.removed.length} 个导出被移除（默认只报告，退出码 0）\n`);
    }
  } catch (err) {
    fail(err && err.message ? err.message : String(err));
  }
} else if (command === '--help' || command === '-h' || command === undefined) {
  process.stdout.write(`${USAGE}\n`);
} else {
  fail(`未知子命令：${command}`);
}
