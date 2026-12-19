#!/usr/bin/env node
/**
 * check-pack.mjs —— npm 发布包清单断言（CI / 本地发布前第二道防线）。
 *
 * 内部运行 `npm pack --dry-run --json`（不落盘、不触发 prepublishOnly / prepack），
 * 解析 tarball 文件列表并断言（2026-12-18 实测 npm 11：files 的 map negation 条目
 * 排除生效，322 文件 0 个 .map）：同时校验必含文件与 sourcemap 确实被排除。
 *   必含  package.json / README.md / LICENSE / NOTICE / CREDITS.md
 *         dist-lib/cesiumgpu.es.mjs、dist-lib/cesiumgpu.umd.js、dist-lib/types/index.d.ts
 *         dist-lib/assets/ 下 ≥1 个 .wasm（draco 解码器）与 ≥1 个 *worker*.js
 *   必不含  public/ src/ tests/ scripts/ docs/ .github/ .omc/ 开头的路径，以及任何 .map
 *
 * 用法：node scripts/check-pack.mjs
 * 退出码：0 通过 / 1 断言失败 / 2 内部异常（npm 不可用或输出不可解析，不吞错误）。
 */
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function runNpmPackJson() {
  const localNpmCli = path.join(REPO, 'node_modules', 'npm', 'bin', 'npm-cli.js');
  let res;
  if (existsSync(localNpmCli)) {
    res = spawnSync(process.execPath, [localNpmCli, 'pack', '--dry-run', '--json'], { cwd: REPO, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
  } else {
    // 固定单串命令经 shell 执行（Windows 的 npm.cmd 不能脱离 shell 启动）；
    // 不经 shell 传 args 数组可避免 Node 22+ 的 DEP0190 弃用警告，且命令为常量无注入面
    res = spawnSync('npm pack --dry-run --json', { cwd: REPO, encoding: 'utf8', shell: true, maxBuffer: 64 * 1024 * 1024 });
  }
  if (res.error) throw new Error(`npm pack 执行失败：${res.error.message}`);
  if (res.status !== 0) {
    throw new Error(`npm pack 退出码 ${res.status}：${((res.stderr ?? '') + (res.stdout ?? '')).slice(0, 800)}`);
  }
  return res.stdout ?? '';
}

function parsePackJson(stdout) {
  try {
    return JSON.parse(stdout.trim());
  } catch {
    const start = stdout.indexOf('[');
    const end = stdout.lastIndexOf(']');
    if (start < 0 || end <= start) throw new Error(`npm pack --json 输出不可解析（前 400 字符）：${stdout.slice(0, 400)}`);
    return JSON.parse(stdout.slice(start, end + 1));
  }
}

const failures = [];
const check = (ok, label) => {
  if (!ok) failures.push(label);
  process.stdout.write(`${ok ? '  ✓' : '  ✗'} ${label}\n`);
};

let entry;
try {
  const parsed = parsePackJson(runNpmPackJson());
  entry = Array.isArray(parsed) ? parsed[0] : parsed;
} catch (err) {
  process.stderr.write(`check-pack 内部异常：${(err && err.message) || err}\n`);
  process.exit(2);
}

const files = (entry && Array.isArray(entry.files)) ? entry.files.map((f) => String(f.path)) : null;
if (!files) {
  process.stderr.write('check-pack 内部异常：npm pack --json 输出缺少 files 数组\n');
  process.exit(2);
}

process.stdout.write(`npm pack --dry-run：${entry.filename ?? '(?)'}，${files.length} 个文件，unpacked ${((entry.unpackedSize ?? 0) / 1024 / 1024).toFixed(2)} MB\n`);

// ── 必含 ─────────────────────────────────────────────────────────────────────
for (const need of ['package.json', 'README.md', 'LICENSE', 'NOTICE', 'CREDITS.md', 'dist-lib/cesiumgpu.es.mjs', 'dist-lib/cesiumgpu.umd.js', 'dist-lib/types/index.d.ts']) {
  check(files.includes(need), `必含 ${need}`);
}
check(files.some((p) => /^dist-lib\/assets\/.+\.wasm$/.test(p)), '必含 dist-lib/assets/ 下 ≥1 个 .wasm（draco 解码器随包分发）');
check(files.some((p) => /^dist-lib\/assets\/.+worker.+\.js$/.test(p)), '必含 dist-lib/assets/ 下 ≥1 个 *worker*.js');

// ── 必不含 ───────────────────────────────────────────────────────────────────
const FORBIDDEN_PREFIXES = ['public/', 'src/', 'tests/', 'scripts/', 'docs/', '.github/', '.omc/'];
for (const prefix of FORBIDDEN_PREFIXES) {
  check(!files.some((p) => p.startsWith(prefix)), `不含 ${prefix}（演示素材 / 源码 / 测试不进 npm 包）`);
}
const maps = files.filter((p) => p.endsWith('.map'));
check(maps.length === 0, `不含任何 .map sourcemap（实测排除生效；若此项失败说明 negation 失效，共 ${maps.length} 个）`);

if (failures.length > 0) {
  process.stdout.write(`\ncheck-pack 失败：${failures.length} 条断言不满足\n`);
  process.exit(1);
}
process.stdout.write('check-pack 通过\n');
