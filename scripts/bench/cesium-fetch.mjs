#!/usr/bin/env node
/**
 * cesium-fetch.mjs — 获取 / 校验 / 解包 CesiumJS 1.148.1 到 `.omc/tmp/bench-cesium/`（幂等、可离线）。
 *
 * 流程（幂等）：
 *   1) 缓存有效（marker.json + 版本 + integrity + Build/<flavor>/Cesium.js 齐全）→ 直接复用；
 *   2) `--offline` 且缓存缺失/无效 → 返回可识别的 skip（`skipped:true`, `reason:'cesium-cache-missing'`），不抛异常；
 *   3) 联网：`npm view cesium@<ver> dist.integrity dist.tarball --json` 拿 integrity →
 *      `npm pack cesium@<ver> --pack-destination <tmp>` 下载 tgz → sha512 与 integrity 比对
 *      （不符则**删除 tgz** 并报错）→ 系统 `tar` 解包到临时目录 → 校验 `package/package.json.version`
 *      与解包树无越界路径 → 原子迁移到 `.omc/tmp/bench-cesium/cesium-1.148.1/` → 写 marker.json。
 *
 * 安全/归属：Apache-2.0 外部参照物，只落 `.omc/tmp/`（gitignored），永不进 src/public/dist；
 * 解包产物只作为静态文件被只读托管，不执行包内脚本。下载物全程在独立空目录内处理。
 *
 * 用法：node scripts/bench/cesium-fetch.mjs [--offline] [--json] [--help]
 * 退出码：0 = 缓存可用（含离线缺缓存的 skip）；1 = 下载/校验/解包失败；2 = 用法/内部异常。
 */
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export const CESIUM_VERSION = '1.148.1';
export const PACKAGE_NAME = 'cesium';
/** 缓存根（相对仓库根；`.omc/` 已 gitignore）。 */
export const CACHE_ROOT_REL = '.omc/tmp/bench-cesium';
export const MARKER_NAME = 'marker.json';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const IS_WIN = process.platform === 'win32';

// ── 纯函数（tests/bench/compareCesium.spec.ts 直接覆盖）─────────────────────

/**
 * 解析 SRI 字符串（可含空格分隔多项），取 `sha512-<base64>` 项。
 * @param {unknown} integrity
 * @returns {{algorithm:'sha512', digest:string} | null} 非法 / 不支持算法 → null
 */
export function parseIntegrity(integrity) {
  if (typeof integrity !== 'string') return null;
  for (const token of integrity.trim().split(/\s+/)) {
    if (!token.startsWith('sha512-')) continue;
    const digest = token.slice('sha512-'.length);
    if (!/^[A-Za-z0-9+/]+={0,2}$/.test(digest)) return null;
    const raw = Buffer.from(digest, 'base64');
    // sha512 = 64 字节摘要；re-encode 校验 base64 规范（防截断 / 带空白）。
    if (raw.length !== 64 || raw.toString('base64') !== digest) return null;
    return { algorithm: 'sha512', digest };
  }
  return null;
}

/** 计算字节块的 SRI（sha512-<base64>）。 */
export function computeSRI(data) {
  return 'sha512-' + createHash('sha512').update(data).digest('base64');
}

/** 实际文件字节的 SRI 是否与期望 integrity 一致；任一方非法 → false。 */
export function integrityMatches(actualIntegrity, expectedIntegrity) {
  const a = parseIntegrity(actualIntegrity);
  const b = parseIntegrity(expectedIntegrity);
  if (!a || !b) return false;
  return a.digest === b.digest;
}

/** 候选路径是否落在 root 目录内（解析后前缀比较；root 自身算在内）。 */
export function isPathInsideRoot(rootDir, candidate) {
  if (typeof rootDir !== 'string' || typeof candidate !== 'string') return false;
  if (candidate.includes('\0') || rootDir.includes('\0')) return false;
  const root = path.resolve(rootDir);
  const resolved = path.resolve(candidate);
  return resolved === root || resolved.startsWith(root + path.sep);
}

/**
 * 在解包产物根（含 package.json 的目录）里定位 Cesium 构建目录（含 Cesium.js）。
 * 1.148.1 实际布局为 `Build/Cesium/Cesium.js`（另有 `Build/CesiumUnminified/`），
 * 这里按候选顺序探测并扫描 `Build/*` 兜底。
 * @returns {string | null} 相对 pkgRoot 的 POSIX 路径；未找到 → null
 */
export function resolveBuildDir(pkgRoot) {
  const candidates = [
    ['Build', 'Cesium'],
    ['Build', 'CesiumUnminified'],
  ];
  for (const parts of candidates) {
    if (fs.existsSync(path.join(pkgRoot, ...parts, 'Cesium.js'))) return parts.join('/');
  }
  const buildRoot = path.join(pkgRoot, 'Build');
  let entries = [];
  try { entries = fs.readdirSync(buildRoot, { withFileTypes: true }); } catch { return null; }
  for (const ent of entries) {
    if (!ent.isDirectory()) continue;
    if (fs.existsSync(path.join(buildRoot, ent.name, 'Cesium.js'))) return `Build/${ent.name}`;
  }
  return null;
}

/** 解析 `npm view <pkg>@<ver> dist.integrity dist.tarball --json` 的 stdout（字段名容错）。 */
export function parseNpmViewOutput(stdout) {
  let obj;
  try { obj = JSON.parse(String(stdout || '').trim()); } catch { return { integrity: null, tarball: null }; }
  if (typeof obj === 'string') return { integrity: null, tarball: obj };
  if (!obj || typeof obj !== 'object') return { integrity: null, tarball: null };
  const integrity = obj.integrity ?? obj['dist.integrity'] ?? (obj.dist && obj.dist.integrity) ?? null;
  const tarball = obj.tarball ?? obj['dist.tarball'] ?? (obj.dist && obj.dist.tarball) ?? null;
  return {
    integrity: typeof integrity === 'string' ? integrity : null,
    tarball: typeof tarball === 'string' ? tarball : null,
  };
}

/**
 * 检查缓存状态（只读）。
 * @returns {{status:'valid'|'missing'|'invalid', dir:string, marker:object|null, buildDir:string|null, reason:string|null}}
 */
export function getCacheState(cacheRoot, version = CESIUM_VERSION) {
  const dir = path.join(cacheRoot, `cesium-${version}`);
  const out = { status: 'missing', dir, marker: null, buildDir: null, reason: null };
  if (!fs.existsSync(dir)) { out.reason = 'cache-dir-missing'; return out; }
  const markerPath = path.join(dir, MARKER_NAME);
  if (!fs.existsSync(markerPath)) { out.status = 'invalid'; out.reason = 'marker-missing'; return out; }
  let marker;
  try {
    marker = JSON.parse(fs.readFileSync(markerPath, 'utf8'));
  } catch (e) {
    out.status = 'invalid';
    out.reason = `marker-unreadable: ${e && e.message ? e.message : String(e)}`;
    return out;
  }
  out.marker = marker;
  if (!marker || typeof marker !== 'object' || marker.version !== version) {
    out.status = 'invalid';
    out.reason = `version-mismatch: expected ${version}, got ${marker && marker.version}`;
    return out;
  }
  if (!parseIntegrity(marker.integrity)) {
    out.status = 'invalid';
    out.reason = 'marker-bad-integrity';
    return out;
  }
  const tries = [];
  if (typeof marker.buildDir === 'string') tries.push(marker.buildDir);
  tries.push('Build/Cesium', 'Build/CesiumUnminified');
  let found = null;
  for (const rel of tries) {
    const abs = path.join(dir, ...rel.split('/'));
    if (!isPathInsideRoot(dir, abs)) continue;
    if (fs.existsSync(path.join(abs, 'Cesium.js'))) { found = abs; break; }
  }
  if (!found) {
    const auto = resolveBuildDir(dir);
    if (auto) found = path.join(dir, ...auto.split('/'));
  }
  if (!found) { out.status = 'invalid'; out.reason = 'build-dir-missing (Build/*/Cesium.js)'; return out; }
  out.status = 'valid';
  out.buildDir = found;
  return out;
}

// ── 进程 / 文件工具 ──────────────────────────────────────────────────────────

/** Windows cmd 单参数加双引号（空白 / 元字符 / 空串）。 */
function quoteWinArg(a) {
  const s = String(a);
  return /[\s"^&|<>()]/.test(s) ? `"${s.replace(/"/g, '\\"')}"` : s;
}

/**
 * 跑 npm（Windows 上 npm 是 .cmd，必须经 shell；命令拼成单串避免
 * DEP0190「args 数组 + shell:true」弃用告警）。
 */
function runNpm(args, { timeoutMs = 180000, cwd = REPO } = {}) {
  const cmd = ['npm', ...args.map(quoteWinArg)].join(' ');
  const res = spawnSync(cmd, {
    cwd,
    shell: true,
    encoding: 'utf8',
    timeout: timeoutMs,
    windowsHide: true,
    env: { ...process.env, npm_config_update_notifier: 'false' },
  });
  return {
    status: res.status,
    error: res.error ? String(res.error.message || res.error) : null,
    stdout: res.stdout || '',
    stderr: res.stderr || '',
  };
}

/**
 * 解包计划（纯函数，tests 直接覆盖）：
 * tgz 一律先复制进解包工作目录、用**纯相对文件名**喂 tar（cwd = 解包目录），
 * 参数里绝不出现盘符绝对路径 —— MSYS/GNU tar 会把 `D:` 解析成远程主机名（rsh）。
 * @param {string} tgzAbsPath 下载的 tgz 绝对路径（只用于复制，不进 tar 参数）
 * @param {string} stageDir   解包工作目录绝对路径（只用于复制目标与 spawn cwd）
 * @returns {{tarName:string, args:string[], tgzInStage:string}}
 */
export function buildTarExtractPlan(tgzAbsPath, stageDir) {
  const tarName = 'package.tgz';
  return {
    tarName,
    args: ['-xzf', tarName],
    tgzInStage: path.join(stageDir, tarName),
  };
}

/** 选 tar 可执行文件：Windows 优先系统自带 bsdtar（能吃盘符路径、无 rsh 语义）。 */
function resolveTarCommand() {
  if (IS_WIN) {
    const sysTar = path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe');
    if (fs.existsSync(sysTar)) return sysTar;
  }
  return 'tar';
}

/** 解包：spawn 不经 shell、cwd = 解包目录、参数全相对（见 buildTarExtractPlan）。 */
function runTar(args, { timeoutMs = 180000, cwd } = {}) {
  const res = spawnSync(resolveTarCommand(), args, {
    cwd: cwd || undefined,
    encoding: 'utf8',
    timeout: timeoutMs,
    windowsHide: true,
  });
  return {
    status: res.status,
    error: res.error ? String(res.error.message || res.error) : null,
    stdout: res.stdout || '',
    stderr: res.stderr || '',
  };
}

/** 校验解包树内所有条目（含符号链接目标）解析后仍在根内；返回越界列表。 */
export function findEscapingEntries(rootDir) {
  const root = path.resolve(rootDir);
  const bad = [];
  const stack = [root];
  while (stack.length) {
    const cur = stack.pop();
    let entries;
    try { entries = fs.readdirSync(cur, { withFileTypes: true }); } catch { continue; }
    for (const ent of entries) {
      const abs = path.join(cur, ent.name);
      if (ent.isSymbolicLink()) {
        let target = null;
        try { target = fs.readlinkSync(abs); } catch { target = null; }
        if (target !== null) {
          const resolved = path.resolve(cur, target);
          if (!isPathInsideRoot(root, resolved)) bad.push(path.relative(root, abs) + ' -> ' + target);
        }
        continue;
      }
      if (ent.isDirectory()) stack.push(abs);
    }
  }
  return bad;
}

function rmSafe(p) {
  try { fs.rmSync(p, { recursive: true, force: true }); } catch { /* 清理失败不掩盖主流程错误 */ }
}

// ── 主流程 ───────────────────────────────────────────────────────────────────

/**
 * 确保 CesiumJS 缓存可用。
 * @param {{offline?: boolean, cacheRoot?: string, log?: (msg:string)=>void}} [opts]
 * @returns {{ok:boolean, skipped:boolean, reason:string|null, source:'cache'|'download'|null,
 *            dir:string|null, buildDir:string|null, version:string, integrity:string|null,
 *            tarball:string|null, error:string|null}}
 */
export function ensureCesiumCache(opts = {}) {
  const { offline = false, cacheRoot = path.join(REPO, CACHE_ROOT_REL), log = () => {} } = opts;
  const empty = {
    ok: false, skipped: false, reason: null, source: null, dir: null, buildDir: null,
    version: CESIUM_VERSION, integrity: null, tarball: null, error: null,
  };
  const state = getCacheState(cacheRoot);
  if (state.status === 'valid') {
    log(`[cesium-fetch] 缓存可用：${state.dir}（buildDir=${path.relative(state.dir, state.buildDir)}）`);
    return {
      ...empty, ok: true, source: 'cache', dir: state.dir, buildDir: state.buildDir,
      integrity: state.marker.integrity, tarball: state.marker.tarball ?? null,
    };
  }
  if (offline) {
    log(`[cesium-fetch] --offline 且缓存不可用（${state.status}: ${state.reason}）→ skip`);
    return { ...empty, skipped: true, reason: 'cesium-cache-missing', error: null };
  }

  // 1) registry 元数据（integrity + tarball URL）
  //    npm 用私有缓存目录：全局 npm 缓存可能存有损坏的 gz（Z_DATA_ERROR），
  //    且不污染用户缓存；该目录随 .omc/ 一起可随时删除。
  fs.mkdirSync(cacheRoot, { recursive: true });
  const npmCacheDir = path.join(cacheRoot, '.npm-cache');
  log(`[cesium-fetch] 查询 ${PACKAGE_NAME}@${CESIUM_VERSION} 的 dist.integrity…`);
  const view = runNpm(['view', `${PACKAGE_NAME}@${CESIUM_VERSION}`, 'dist.integrity', 'dist.tarball', '--json', '--cache', npmCacheDir]);
  if (view.status !== 0) {
    return { ...empty, error: `npm view 失败（退出码 ${view.status}）：${(view.stderr || view.stdout || view.error || '').trim().slice(0, 400)}` };
  }
  const meta = parseNpmViewOutput(view.stdout);
  if (!parseIntegrity(meta.integrity)) {
    return { ...empty, error: `npm view 未返回合法 sha512 integrity：${String(meta.integrity).slice(0, 120)}` };
  }

  // 2) 独立空目录里下载（不污染缓存目录）
  const work = path.join(cacheRoot, `.work-${process.pid}-${Date.now()}`);
  const packDir = path.join(work, 'pack');
  const stageDir = path.join(work, 'stage');
  fs.mkdirSync(packDir, { recursive: true });
  fs.mkdirSync(stageDir, { recursive: true });
  try {
    log(`[cesium-fetch] npm pack ${PACKAGE_NAME}@${CESIUM_VERSION} → ${packDir}`);
    const pack = runNpm(['pack', `${PACKAGE_NAME}@${CESIUM_VERSION}`, '--pack-destination', packDir, '--cache', npmCacheDir]);
    if (pack.status !== 0) {
      // npm pack 偶发在「下载完成、文件已落盘」后于内部 zlib/tar 校验阶段报 Z_DATA_ERROR
      // 并以非零退出（实测：产物字节与 registry integrity 完全一致仍退出 -3）。
      // 不在此硬失败：产物 tgz 随后必须通过我们自己的 sha512 完整性校验，那才是安全闸门。
      log(`[cesium-fetch] npm pack 退出码 ${pack.status}（若产物 tgz 通过 sha512 校验则继续）：${(pack.stderr || pack.stdout || pack.error || '').trim().slice(0, 200)}`);
    }
    const tgzName = fs.readdirSync(packDir).find((n) => n.toLowerCase().endsWith('.tgz'));
    if (!tgzName) return { ...empty, error: `npm pack 未在 ${packDir} 产出 .tgz` };
    const tgzPath = path.join(packDir, tgzName);

    // 3) integrity 校验（不符立刻删除 tgz）
    const actual = computeSRI(fs.readFileSync(tgzPath));
    if (!integrityMatches(actual, meta.integrity)) {
      rmSafe(tgzPath);
      return {
        ...empty,
        error: `tarball integrity 不符（期望 ${meta.integrity.slice(0, 32)}…，实际 ${actual.slice(0, 32)}…），已删除下载物`,
      };
    }
    log(`[cesium-fetch] integrity 校验通过（sha512 匹配）`);

    // 4) 解包到独立 staging 目录：tgz 先复制进解包目录，再用相对名 + cwd 喂 tar
    //    （避免 MSYS/GNU tar 把 `D:` 当远程主机；见 buildTarExtractPlan）。
    const plan = buildTarExtractPlan(tgzPath, stageDir);
    fs.copyFileSync(tgzPath, plan.tgzInStage);
    const tar = runTar(plan.args, { cwd: stageDir });
    if (tar.status !== 0) {
      const detail = (tar.stderr || tar.error || '').trim().slice(0, 400);
      return { ...empty, error: `tar 解包失败（退出码 ${tar.status}${tar.error ? '，' + tar.error : ''}）：${detail}` };
    }
    const escaping = findEscapingEntries(stageDir);
    if (escaping.length > 0) {
      return { ...empty, error: `解包树存在越界条目（拒绝使用）：${escaping.slice(0, 5).join('; ')}` };
    }
    const pkgRoot = path.join(stageDir, 'package');
    const pkgJsonPath = path.join(pkgRoot, 'package.json');
    if (!fs.existsSync(pkgJsonPath)) return { ...empty, error: '解包产物缺少 package/package.json' };
    let pkgJson;
    try { pkgJson = JSON.parse(fs.readFileSync(pkgJsonPath, 'utf8')); } catch (e) {
      return { ...empty, error: `package/package.json 非法 JSON：${e && e.message ? e.message : e}` };
    }
    if (pkgJson.version !== CESIUM_VERSION) {
      return { ...empty, error: `包版本不符：期望 ${CESIUM_VERSION}，实际 ${pkgJson.version}` };
    }
    const buildRel = resolveBuildDir(pkgRoot);
    if (!buildRel) return { ...empty, error: '解包产物中找不到 Build/*/Cesium.js（上游包布局变化？）' };

    // 5) 原子迁移：stage/package → <cacheRoot>/cesium-<ver> → 写 marker
    const finalDir = path.join(cacheRoot, `cesium-${CESIUM_VERSION}`);
    const markerPath = path.join(finalDir, MARKER_NAME);
    fs.mkdirSync(finalDir, { recursive: true });
    // 仅迁入 Build 与 package.json（页面只用 Build/Cesium 的静态资产；其余省空间）。
    for (const top of ['Build', 'package.json', 'LICENSE.md', 'LICENSE']) {
      const src = path.join(pkgRoot, top);
      if (!fs.existsSync(src)) continue;
      const dst = path.join(finalDir, top);
      rmSafe(dst);
      fs.renameSync(src, dst);
    }
    const marker = {
      name: PACKAGE_NAME,
      version: CESIUM_VERSION,
      integrity: meta.integrity,
      tarball: meta.tarball ?? null,
      buildDir: buildRel, // 相对 finalDir：Build/Cesium（此前误写成去掉首段的 Cesium，只靠候选回退命中）
      fetchedAt: new Date().toISOString(),
    };
    const tmpMarker = markerPath + '.tmp';
    fs.writeFileSync(tmpMarker, JSON.stringify(marker, null, 2) + '\n');
    fs.renameSync(tmpMarker, markerPath);

    const finalState = getCacheState(cacheRoot);
    if (finalState.status !== 'valid') {
      return { ...empty, error: `迁移后缓存校验失败：${finalState.reason}` };
    }
    log(`[cesium-fetch] 已缓存到 ${finalDir}（buildDir=${marker.buildDir}）`);
    return {
      ...empty, ok: true, source: 'download', dir: finalDir, buildDir: finalState.buildDir,
      integrity: marker.integrity, tarball: marker.tarball,
    };
  } finally {
    rmSafe(work);
  }
}

// ── CLI ──────────────────────────────────────────────────────────────────────

export async function main(argv = process.argv.slice(2)) {
  const opts = { offline: false, json: false, help: false };
  for (const a of argv) {
    if (a === '--offline') opts.offline = true;
    else if (a === '--json') opts.json = true;
    else if (a === '--help' || a === '-h') opts.help = true;
    else {
      process.stderr.write(`[cesium-fetch] 未知参数：${a}\n`);
      return 2;
    }
  }
  if (opts.help) {
    process.stdout.write(
      '用法：node scripts/bench/cesium-fetch.mjs [--offline] [--json]\n' +
      `  获取/校验/解包 CesiumJS ${CESIUM_VERSION} 到 ${CACHE_ROOT_REL}/cesium-${CESIUM_VERSION}/\n` +
      '  --offline  不联网；缓存缺失时输出 skipped:true（退出码 0）\n' +
      '  --json     stdout 只输出结果 JSON\n',
    );
    return 0;
  }
  try {
    const log = opts.json ? (m) => process.stderr.write(m + '\n') : (m) => process.stdout.write(m + '\n');
    const res = ensureCesiumCache({ offline: opts.offline, log });
    if (opts.json) process.stdout.write(JSON.stringify(res, null, 2) + '\n');
    else if (res.ok) process.stdout.write(`OK (${res.source}) ${res.dir}\n`);
    else if (res.skipped) process.stdout.write(`SKIP ${res.reason}\n`);
    else process.stderr.write(`ERROR ${res.error}\n`);
    return res.ok || res.skipped ? 0 : 1;
  } catch (e) {
    process.stderr.write(`[cesium-fetch] 内部异常：${(e && e.stack) || e}\n`);
    return 2;
  }
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
if (isMain) {
  main().then((code) => { process.exitCode = code; });
}
