#!/usr/bin/env node
/**
 * release-check.mjs —— 发布前一致性门禁（零依赖；owner 在发布提交上运行）。
 *
 * 只读：不联网、不构建、不发布、不改任何文件。用法：
 *   npm run release:check            （= node scripts/release-check.mjs）
 * 前置：先 `npm run build:lib` 产出 dist-lib/ —— `npm pack --dry-run` 不触发 prepublishOnly，
 * 缺产物时本脚本直接报错并提示，不会替你构建。
 *
 * 检查项（任一 ✗ → 退出码 1；内部异常 → 2；全过 → 0）：
 *   R0 工作树干净：`git status --porcelain` 无输出（发布内容必须等于提交内容）。
 *   R1 版本三处一致：
 *     R1a package.json 的 version 是严格 SemVer；
 *     R1b package-lock.json 顶层 version 与 packages[""].version 都等于它；
 *     R1c CHANGELOG.md 有已定格的 `## [<version>] - YYYY-MM-DD` 段（带合法日期、非空），
 *         且文件里没有比它更高的版本段；
 *     R1d CHANGELOG.md 的 `## [Unreleased]` 段是空模板（只允许空的 `###` 小节）——
 *         有条目说明还有未定格的改动。
 *   R2 tag 一致性（只读本仓库的 refs/tags）：
 *     R2a 不存在版本号大于当前版本的 tag（否则当前版本号落后于已打过的 tag）；
 *     R2b 小于当前版本的最高 tag 必须是 HEAD 的祖先（当前分支须从已发布版本延伸）；
 *     R2c `v<version>`：尚不存在 → 提示「发布前正常」；已存在 → 必须指向 HEAD，
 *         否则说明打完 tag 之后又提交了新内容（此时不能再以同一版本发布）。
 *   R3 npm 包清单：复用 scripts/check-pack.mjs（内部跑 `npm pack --dry-run --json` 并断言
 *      必含 / 必不含清单），不重复实现。
 *
 * 与 CI 的关系：CI 已有 check-pack；本脚本是 owner 发布前的最后一道人工门禁，不进 CI。
 */
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..');

// ----------------------------- SemVer -----------------------------
/** SemVer 2.0.0 官方正则（semver.org）：捕获组 1..5 = major / minor / patch / prerelease / build。 */
const SEMVER_RE = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$/;

/** 解析严格 SemVer；非法返回 null。返回 { raw, major, minor, patch, pre: string[] }。 */
export function parseSemver(v) {
  if (typeof v !== 'string') return null;
  const s = v.trim();
  const m = SEMVER_RE.exec(s);
  if (!m) return null;
  return { raw: s, major: Number(m[1]), minor: Number(m[2]), patch: Number(m[3]), pre: m[4] ? m[4].split('.') : [] };
}

/** SemVer §11 优先级比较：a<b → -1，相等 → 0，a>b → 1（build 元数据不参与）。 */
export function compareSemver(a, b) {
  for (const k of ['major', 'minor', 'patch']) {
    if (a[k] !== b[k]) return a[k] < b[k] ? -1 : 1;
  }
  if (a.pre.length === 0 || b.pre.length === 0) {
    return a.pre.length === b.pre.length ? 0 : (a.pre.length === 0 ? 1 : -1); // 无预发布 > 有预发布
  }
  for (let i = 0; i < Math.max(a.pre.length, b.pre.length); i += 1) {
    const x = a.pre[i];
    const y = b.pre[i];
    if (x === undefined) return -1; // 较短的预发布前缀优先级更低
    if (y === undefined) return 1;
    const xn = /^\d+$/.test(x);
    const yn = /^\d+$/.test(y);
    if (xn && yn) {
      if (x !== y) return BigInt(x) < BigInt(y) ? -1 : 1;
    } else if (xn !== yn) {
      return xn ? -1 : 1; // 数字标识符 < 字母数字标识符
    } else if (x !== y) {
      return x < y ? -1 : 1;
    }
  }
  return 0;
}

// ----------------------------- CHANGELOG -----------------------------
/** `## [name] - date`（Keep a Changelog 版本段标题）。 */
const SECTION_RE = /^## \[([^\]]+)\][ \t]*(?:-[ \t]*(.*))?$/;
const DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;

/** 解析 CHANGELOG：返回 { unreleased, versions }；unreleased 是段对象或 null，versions 按 SemVer 从高到低。 */
export function parseChangelog(text) {
  const sections = [];
  let cur = null;
  const lines = String(text).split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    const m = SECTION_RE.exec(line);
    if (m) {
      cur = { name: m[1].trim(), date: (m[2] || '').trim(), line: i + 1, body: [] };
      sections.push(cur);
    } else if (/^## /.test(line)) {
      cur = null; // 其它二级标题终止当前段
    } else if (cur) {
      cur.body.push(line);
    }
  }
  const unreleased = sections.find((s) => s.name.toLowerCase() === 'unreleased') || null;
  const versions = sections.filter((s) => parseSemver(s.name)).sort((a, b) => compareSemver(parseSemver(b.name), parseSemver(a.name)));
  return { unreleased, versions, sections };
}

/** 段内是否有条目：忽略空行、各级标题、HTML 注释；围栏代码块里的内容算条目。
 *  `[Unreleased]` 与版本段共用（版本段也要求至少一条条目）。 */
export function unreleasedHasEntries(body) {
  let inFence = false;
  let inComment = false;
  for (const raw of body) {
    const line = String(raw).trim();
    if (line.startsWith('```') || line.startsWith('~~~')) {
      inFence = !inFence;
      continue;
    }
    if (inFence) return true;
    if (inComment) {
      if (line.includes('-->')) inComment = false;
      continue;
    }
    if (line.startsWith('<!--')) {
      if (!line.includes('-->')) inComment = true;
      continue;
    }
    if (!line || line.startsWith('#')) continue;
    return true;
  }
  return false;
}

function validDate(s) {
  const m = DATE_RE.exec(s);
  if (!m) return false;
  const d = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])));
  return d.getUTCFullYear() === Number(m[1]) && d.getUTCMonth() === Number(m[2]) - 1 && d.getUTCDate() === Number(m[3]);
}

// ----------------------------- 检查（纯函数） -----------------------------
const pass = (id, label, detail = '') => ({ id, level: 'pass', label, detail });
const fail = (id, label, detail) => ({ id, level: 'fail', label, detail });
const info = (id, label, detail) => ({ id, level: 'info', label, detail });

/**
 * R1：版本三处一致。
 * @param {{pkgVersion:string, lockVersion?:string, lockRootVersion?:string, changelog:string}} facts
 * @returns {Array<{id:string, level:'pass'|'fail', label:string, detail:string}>}
 */
export function checkVersions({ pkgVersion, lockVersion, lockRootVersion, changelog }) {
  const out = [];
  const cur = parseSemver(pkgVersion);
  if (!cur) {
    out.push(fail('R1a', 'package.json 的 version 是严格 SemVer', `实际：${JSON.stringify(pkgVersion)}；修正：写成 X.Y.Z（可带 -pre / +build，禁止前导零）`));
    // 版本号本身不合法时，后续比较没有意义，直接返回
    return out;
  }
  out.push(pass('R1a', 'package.json 的 version 是严格 SemVer', pkgVersion));

  const lockOk = lockVersion === pkgVersion && lockRootVersion === pkgVersion;
  out.push(lockOk
    ? pass('R1b', 'package-lock.json 的 version 与 packages[""].version 同步', `${lockVersion} / ${lockRootVersion}`)
    : fail('R1b', 'package-lock.json 的 version 与 packages[""].version 同步',
      `实际：${lockVersion} / ${lockRootVersion}，期望都是 ${pkgVersion}；修正：在干净树执行 npm version ${pkgVersion} --no-git-tag-version`));

  const parsed = parseChangelog(changelog);
  // R1d 先算后放：输出顺序保持 R1a → R1b → R1c → R1d
  const r1d = !parsed.unreleased
    ? fail('R1d', 'CHANGELOG.md 保留 `## [Unreleased]` 段', '文件里找不到 `## [Unreleased]` 标题')
    : (unreleasedHasEntries(parsed.unreleased.body)
      ? fail('R1d', 'CHANGELOG.md 的 `## [Unreleased]` 段是空模板', `第 ${parsed.unreleased.line} 行起仍有条目：先把这些改动移入版本段（或另开版本）再发布`)
      : pass('R1d', 'CHANGELOG.md 的 `## [Unreleased]` 段是空模板'));
  const finish = (r1c) => { out.push(r1c, r1d); return out; };

  const mine = parsed.sections.filter((s) => s.name === pkgVersion);
  if (mine.length === 0) {
    return finish(fail('R1c', `CHANGELOG.md 有已定格的 \`## [${pkgVersion}] - YYYY-MM-DD\` 段`, '找不到该版本段；修正：把 `[Unreleased]` 的条目定格进这个版本段'));
  }
  if (mine.length > 1) {
    return finish(fail('R1c', `CHANGELOG.md 里 \`## [${pkgVersion}]\` 只出现一次`, `出现 ${mine.length} 次：第 ${mine.map((s) => s.line).join(' / ')} 行`));
  }
  const sec = mine[0];
  if (!validDate(sec.date)) {
    return finish(fail('R1c', `CHANGELOG.md 的 \`## [${pkgVersion}]\` 段带合法日期`, `实际：${JSON.stringify(sec.date)}；修正：标题写成 \`## [${pkgVersion}] - YYYY-MM-DD\`（实际发布日）`));
  }
  const newer = parsed.versions.filter((s) => compareSemver(parseSemver(s.name), cur) > 0);
  if (newer.length > 0) {
    return finish(fail('R1c', 'CHANGELOG.md 里没有比当前版本更高的版本段',
      `发现更高的版本段：${newer.map((s) => `[${s.name}]（第 ${s.line} 行）`).join('、')}；package.json 的版本号落后于 CHANGELOG`));
  }
  if (!unreleasedHasEntries(sec.body)) {
    return finish(fail('R1c', `CHANGELOG.md 的 \`## [${pkgVersion}]\` 段非空`, `第 ${sec.line} 行起的版本段没有任何条目`));
  }
  return finish(pass('R1c', `CHANGELOG.md 有已定格的 \`## [${pkgVersion}] - ${sec.date}\` 段`, `第 ${sec.line} 行；已是文件里最高的版本段`));
}

/**
 * R2：tag 一致性。
 * @param {{version:string, tags:Array<{name:string, commit:string}>, head:string, isAncestor:(commit:string, head:string)=>boolean}} facts
 */
export function checkTags({ version, tags, head, isAncestor }) {
  const out = [];
  const cur = parseSemver(version);
  if (!cur) return out; // R1a 已经报错
  const withVer = tags.map((t) => ({ ...t, ver: parseSemver(t.name.replace(/^v/, '')) }));
  const versionTags = withVer.filter((t) => t.ver);
  const ignored = withVer.length - versionTags.length;

  const newer = versionTags.filter((t) => compareSemver(t.ver, cur) > 0);
  out.push(newer.length === 0
    ? pass('R2a', '没有比当前版本更高的 tag', ignored ? `忽略 ${ignored} 个非版本 tag` : '')
    : fail('R2a', '没有比当前版本更高的 tag',
      `已存在 ${newer.map((t) => t.name).join('、')}：当前版本 ${version} 落后于已打过的 tag；修正：把版本升到更高`));

  const prev = versionTags.filter((t) => compareSemver(t.ver, cur) < 0).sort((a, b) => compareSemver(b.ver, a.ver))[0];
  if (!prev) {
    out.push(info('R2b', '仓库里没有早于当前版本的 tag', '首次发布时属正常'));
  } else {
    const ok = isAncestor(prev.commit, head);
    out.push(ok
      ? pass('R2b', '上一个 tag 是 HEAD 的祖先', `${prev.name}（${prev.commit.slice(0, 7)}）`)
      : fail('R2b', '上一个 tag 是 HEAD 的祖先', `${prev.name}（${prev.commit.slice(0, 7)}）不在 HEAD 的历史里：当前分支不是从已发布版本延伸出来的`));
  }

  const want = `v${version}`;
  const mine = versionTags.filter((t) => compareSemver(t.ver, cur) === 0);
  if (mine.length === 0) {
    out.push(info('R2c', `tag ${want} 尚未创建`, '发布前属正常；打完 tag 后重跑应显示指向 HEAD'));
  } else {
    const badName = mine.filter((t) => t.name !== want);
    const notHead = mine.filter((t) => t.name === want && t.commit !== head);
    if (badName.length > 0) {
      out.push(fail('R2c', `当前版本的 tag 名为 ${want}`, `实际：${badName.map((t) => t.name).join('、')}；修正：tag 名约定为 v<version>`));
    } else if (notHead.length > 0) {
      out.push(fail('R2c', `tag ${want} 指向 HEAD`, `实际指向 ${notHead[0].commit.slice(0, 7)}，HEAD 是 ${head.slice(0, 7)}：打完 tag 之后又有新提交，不能再用这个版本发布；修正：升版本号`));
    } else {
      out.push(pass('R2c', `tag ${want} 指向 HEAD`, head.slice(0, 7)));
    }
  }
  return out;
}

/** R0：工作树干净（`git status --porcelain` 的输出，空串 = 干净）。 */
export function checkCleanTree(porcelain) {
  const lines = String(porcelain).split(/\r?\n/).filter((l) => l.trim());
  return lines.length === 0
    ? pass('R0', '工作树干净')
    : fail('R0', '工作树干净', `有 ${lines.length} 处未提交 / 未跟踪的改动（如 ${lines[0].trim()}）：先提交或清理，发布内容必须等于提交内容`);
}

// ----------------------------- 仓库事实（只读） -----------------------------
function git(argv) {
  const res = spawnSync('git', argv, { cwd: REPO, encoding: 'utf8' });
  if (res.error) throw new Error(`git ${argv.join(' ')} 无法执行：${res.error.message}`);
  if (res.status !== 0) throw new Error(`git ${argv.join(' ')} 退出码 ${res.status}：${(res.stderr || '').trim().slice(0, 300)}`);
  return res.stdout;
}

export function readRepoFacts() {
  const pkg = JSON.parse(fs.readFileSync(path.join(REPO, 'package.json'), 'utf8'));
  const lock = JSON.parse(fs.readFileSync(path.join(REPO, 'package-lock.json'), 'utf8'));
  const changelog = fs.readFileSync(path.join(REPO, 'CHANGELOG.md'), 'utf8');
  const head = git(['rev-parse', 'HEAD']).trim();
  // annotated tag：objectname 是 tag 对象、*objectname 是指向的提交；轻量 tag：*objectname 为空
  const tags = git(['for-each-ref', 'refs/tags', '--format=%(refname:short)%09%(objectname)%09%(*objectname)'])
    .split(/\r?\n/).filter((l) => l.trim())
    .map((l) => {
      const [name, obj, peeled] = l.split('\t');
      return { name, commit: (peeled || obj).trim() };
    });
  return {
    pkgVersion: pkg.version,
    lockVersion: lock.version,
    lockRootVersion: lock.packages && lock.packages[''] ? lock.packages[''].version : undefined,
    changelog,
    head,
    tags,
    scripts: pkg.scripts || {},
  };
}

/** 汇总所有检查；返回 findings 数组（level: pass / fail / info）。R3 失败时 findings 里有一条 id='R3'。 */
export function runChecks({ skipPack = false } = {}) {
  const facts = readRepoFacts();
  const findings = [checkCleanTree(git(['status', '--porcelain']))];
  findings.push(...checkVersions(facts));
  findings.push(...checkTags({
    version: facts.pkgVersion,
    tags: facts.tags,
    head: facts.head,
    isAncestor: (commit, head) => spawnSync('git', ['merge-base', '--is-ancestor', commit, head], { cwd: REPO }).status === 0,
  }));
  if (!skipPack) {
    if (!fs.existsSync(path.join(REPO, 'dist-lib', 'cesiumgpu.es.mjs'))) {
      findings.push(fail('R3', 'npm 包清单检查（scripts/check-pack.mjs）', 'dist-lib/ 不存在：先执行 npm run build:lib（本脚本不替你构建）'));
    } else {
      const res = spawnSync(process.execPath, [path.join(HERE, 'check-pack.mjs')], { cwd: REPO, stdio: 'inherit' });
      findings.push(res.status === 0
        ? pass('R3', 'npm 包清单检查（scripts/check-pack.mjs）', '明细见上方 check-pack 输出')
        : fail('R3', 'npm 包清单检查（scripts/check-pack.mjs）', `check-pack 退出码 ${res.status}`));
    }
  }
  return { findings, version: facts.pkgVersion, head: facts.head };
}

// ----------------------------- CLI -----------------------------
function main() {
  const started = Date.now();
  const { findings, version, head } = runChecks();
  for (const f of findings) {
    const mark = f.level === 'pass' ? '✓' : (f.level === 'fail' ? '✗' : 'ℹ');
    process.stdout.write(`${mark} ${f.label}${f.detail ? `：${f.detail}` : ''}\n`);
  }
  const failed = findings.filter((f) => f.level === 'fail');
  process.stdout.write(`\nrelease-check ${version} @ ${head.slice(0, 7)}：${failed.length === 0 ? '通过' : `失败 ${failed.length} 项`}（${((Date.now() - started) / 1000).toFixed(1)} s）\n`);
  return failed.length === 0 ? 0 : 1;
}

const invokedDirectly = Boolean(process.argv[1])
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;
if (invokedDirectly) {
  try {
    process.exit(main());
  } catch (err) {
    process.stderr.write(`release-check 内部异常：${(err && err.message) || err}\n`);
    process.exit(2);
  }
}
