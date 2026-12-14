#!/usr/bin/env node
/**
 * docs-check.mjs —— 文档一致性检查器（零依赖，供 CLI / 门禁 / vitest 共用）
 *
 * 用法：
 *   node scripts/docs-check.mjs [--strict] [--json] [路径...]
 *   --strict  发现文档问题时退出码 1（缺省非 strict：只提示，退出码 0）；内部异常一律退出码 2
 *   --json    输出 {ok, files, issues, counts, allowlistHits, staleAllowlist, errors}
 *   路径...   要检查的 md 文件 / 目录（缺省当前目录；目录递归收集 *.md）
 *
 * 检查项（每条输出 `文件:行号 类别 消息`）：
 *   broken-link    相对链接 / 图片目标不存在（http(s) mailto: 纯锚点跳过文件检查）
 *   broken-anchor  #anchor 或 path.md#anchor 在对应 md 的 GitHub 风格标题 slug 里找不到
 *   npm-script     npm run <name> 的 <name> 不在仓库根 package.json scripts（内置 start/test/stop/restart 除外）
 *   import-symbol  ts/js 代码块里（可跨行、去注释后）import { X } from 'cesiumgpu' 的 X 不在导出基线；
 *                  基线文件缺失 → 记入 errors（退出码 2），不静默跳过
 *   repo-path      正文 / 代码块里 src|public|scripts|docs|tests/… 的仓库路径（白名单扩展名）不存在
 *   internal       检查目标不存在 / 基线缺失等内部异常 → stderr + 退出码 2
 *
 * 基线 / 脚本事实按「脚本所在仓库根」解析，与 cwd 无关；链接按「md 所在目录」解析；
 * 仓库路径按「仓库根」解析。忽略：目录忽略 SCAN_SKIP_DIRS；已知现状放行 ALLOWLIST
 * （选「脚本内常量」而非独立 JSON：清单小、随代码一起审查，不必新增配置文件）。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..');
const BASELINE = path.join(REPO, 'scripts', 'api-surface', 'baseline.json');
const PKG = path.join(REPO, 'package.json');

/**
 * 扫描时整目录跳过（不递归进去找 md）。
 * agent-workspace 是子代理草稿区（未纳管），不参与检查；
 * fixtures 是测试夹具（故意写坏的样例文档），只允许显式传路径检查。
 */
export const SCAN_SKIP_DIRS = new Set(['node_modules', 'dist', 'dist-lib', '.omc', '.git', 'agent-workspace', 'fixtures']);
/** repo-path 检查只认「看起来就是仓库内文件」的扩展名；目录引用无扩展名，不在检查范围。 */
export const EXT_WHITELIST = /\.(ts|tsx|js|mjs|cjs|css|html|md|json|wgsl|py)$/;
/** repo-path 检查认可的仓库内前缀。 */
export const PATH_ROOTS = ['src', 'public', 'scripts', 'docs', 'tests', 'bench', 'spikes', 'batch'];
/** npm 自带、无需 scripts 声明的子命令。 */
export const NPM_BUILTIN = new Set(['start', 'test', 'stop', 'restart']);
/**
 * gitignored 构建生成产物目录前缀（相对仓库根 POSIX 路径，带末尾斜杠）。
 * `docs/api/` 由 `npm run docs:api`（typedoc）本地生成、不入 git（见 `.gitignore`）；
 * 不放 ALLOWLIST（否则本机生成过会报 stale、干净检出又会命中），直接豁免存在性检查。
 */
export const GENERATED_PREFIXES = ['docs/api/'];
/** 判断绝对路径是否落在 gitignored 生成产物目录内。 */
export function isGeneratedPath(absPath) {
  const rel = path.relative(REPO, absPath).split(path.sep).join('/');
  return GENERATED_PREFIXES.some((prefix) => rel === prefix.slice(0, -1) || rel.startsWith(prefix));
}
/** 代码块语言（import 检查只看这些语言围栏）。 */
const IMPORT_LANGS = /^(ts|tsx|typescript|javascript|js|mjs|cjs)\b/;

/**
 * 已知现状放行清单（file 为相对仓库根的 POSIX 路径；kind 可省略；match 为消息子串）。
 * 只放行确认为真实文档历史现状的条目，新问题不要往这里加。
 */
export const ALLOWLIST = [
  // CREDITS.md 表格第二列是「上游（Radix / SPZ）源码路径」，不是本仓库布局
  //（本地实现见第一列 src/splats/…）；按下表精确放行上游路径，新路径出现时会真实报出。
  { file: 'CREDITS.md', kind: 'repo-path', match: 'src/core/ply.ts' },
  { file: 'CREDITS.md', kind: 'repo-path', match: 'src/core/spz.ts' },
  { file: 'CREDITS.md', kind: 'repo-path', match: 'src/core/sort.ts' },
  { file: 'CREDITS.md', kind: 'repo-path', match: 'src/core/encoding.ts' },
  { file: 'CREDITS.md', kind: 'repo-path', match: 'src/render/splatParams.ts' },
  { file: 'CREDITS.md', kind: 'repo-path', match: 'src/render/projection.tsl.ts' },
  { file: 'CREDITS.md', kind: 'repo-path', match: 'src/render/projections.tsl.ts' },
  { file: 'CREDITS.md', kind: 'repo-path', match: 'src/render/splatDraw.ts' },
  { file: 'CREDITS.md', kind: 'repo-path', match: 'src/wgpu/WgpuCompact.ts' },
  // 上下文明确注明「出自 Radix」的上游参数源路径
  { file: 'docs/guides/splat.md', kind: 'repo-path', match: 'src/render/splatParams.ts' },
  // ADR-0003 明文记录「已删除」的历史路径——历史记录本身，不是活引用
  { file: 'docs/decisions/0003-compute-particles.md', kind: 'repo-path', match: 'particle-spike.html' },
  { file: 'docs/decisions/0003-compute-particles.md', kind: 'repo-path', match: 'src/effect/ParticleSim.ts' },
  { file: 'docs/decisions/0003-compute-particles.md', kind: 'repo-path', match: 'src/spikes/particle-spike.ts' },
  // 3dtiles.md 引用的类 / 脚本 / 加载器已改名或删除（真实漂移，见交接报告；修文后可删此条）
  { file: 'docs/guides/3dtiles.md', kind: 'repo-path', match: 'src/scene/PointCloudPrimitive.ts' },
  { file: 'docs/guides/3dtiles.md', kind: 'repo-path', match: 'scripts/buildPntsDemo.mjs' },
  { file: 'docs/guides/3dtiles.md', kind: 'repo-path', match: 'src/loader/DracoDecoder.ts' },
  // camera.md 引用旧位置 src/core/CameraFlightPath.ts（实际在 src/scene/）。修文后可删。
  { file: 'docs/guides/camera.md', kind: 'repo-path', match: 'src/core/CameraFlightPath.ts' },
  // 三处目录锚点与正文标题的 GitHub slug 不一致（全角括号「（P0）」去掉后不补连字符）。
  // 正文标题正确、目录链接写错，真实漂移；修文后可删。
  { file: 'docs/guides/camera.md', kind: 'broken-anchor', match: '#9-lookat--trackedentity--zoomto-p0' },
  { file: 'docs/guides/entities.md', kind: 'broken-anchor', match: '#8-动态-propertycallbackproperty与-model--path-p0' },
  { file: 'docs/guides/interaction.md', kind: 'broken-anchor', match: '#7-scenetransforms世界坐标--屏幕像素-p0' },
];

/** decodeURIComponent 的安全版：非法 % 序列原样返回（显式回退，不抛不静默改语义）。 */
function safeDecode(s) {
  try {
    return decodeURIComponent(s);
  } catch {
    return s;
  }
}

const LINK_RE = /(!?)\[([^\]]*)\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+["'][^"']*["'])?\s*\)/g;
const NPM_RE = /\bnpm\s+run\s+([A-Za-z0-9][A-Za-z0-9:._-]*)/g;
/** 多行命名导入：块级文本上全局匹配，[^}] 可跨行。 */
const MULTILINE_IMPORT_RE = /\bimport\s+(?:type\s+)?\{([^}]*)\}\s*from\s*['"]cesiumgpu['"]/g;

/** text[0..index) 里的换行数 + 1 = 1 基行号。 */
function lineAt(text, index) {
  let line = 1;
  for (let i = 0; i < index; i += 1) if (text.charCodeAt(i) === 10) line += 1;
  return line;
}

/**
 * 去注释（自包含实现，不依赖 scripts/check-imports.mjs：本脚本须能独立运行）。
 * 字符级状态机：行注释与块注释替换为等长空白（保留换行 → 行号不变）；
 * 单引号 / 双引号 / 模板串内容原样保留（含转义）。
 */
function stripComments(src) {
  let out = '';
  let i = 0;
  const n = src.length;
  while (i < n) {
    const c = src[i];
    const d = i + 1 < n ? src[i + 1] : '';
    if (c === '/' && d === '/') {
      while (i < n && src[i] !== '\n') { out += ' '; i += 1; }
      continue;
    }
    if (c === '/' && d === '*') {
      out += '  ';
      i += 2;
      while (i < n && !(src[i] === '*' && i + 1 < n && src[i + 1] === '/')) {
        out += src[i] === '\n' ? '\n' : ' ';
        i += 1;
      }
      if (i < n) { out += '  '; i += 2; } // 吃掉收口的 */
      continue;
    }
    if (c === "'" || c === '"' || c === '`') {
      const quote = c;
      out += c;
      i += 1;
      while (i < n) {
        const ch = src[i];
        if (ch === '\\' && i + 1 < n) { out += ch + src[i + 1]; i += 2; continue; }
        out += ch;
        i += 1;
        if (ch === quote) break;
      }
      continue;
    }
    out += c;
    i += 1;
  }
  return out;
}
const PATH_RE = new RegExp(`(?<![\\w./-])((?:${PATH_ROOTS.join('|')})/[A-Za-z0-9_@./-]+)`, 'g');

/** GitHub 风格标题 slug：小写、去标点、保留中日韩字母数字、空白逐个转 -。 */
export function githubSlug(text) {
  let s = String(text).trim();
  // 行内代码内容不参与强调剥离（GitHub 口径：`__init__` 的 slug 是 __init__ 而非 init）：
  // 先暂存为私有区占位符，剥完强调即还原，内容照常参与后续小写 / 去标点 / 空格转 -
  const PUA_OPEN = String.fromCharCode(0xE000);
  const PUA_CLOSE = String.fromCharCode(0xE001);
  const codes = [];
  s = s.replace(/`([^`]*)`/g, (_, code) => `${PUA_OPEN}${codes.push(code) - 1}${PUA_CLOSE}`);
  s = s.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1');
  s = s.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1');
  s = s.replace(/(?<![\w])__([^_]+?)__(?![\w])/g, '$1'); // 成对加粗 __x__
  s = s.replace(/(?<![\w])_([^_]+?)_(?![\w])/g, '$1'); // 成对斜体 _x_；裸下划线（RTC_CENTER 等）保留
  s = s.replace(new RegExp(`${PUA_OPEN}(\\d+)${PUA_CLOSE}`, 'g'), (m, idx) => codes[Number(idx)] ?? m);
  s = s.toLowerCase();
  s = s.replace(/[^\p{L}\p{N}\p{M}\s_-]/gu, ''); // 去标点（Unicode 感知，CJK 保留）
  s = s.replace(/\s/g, '-');
  return s;
}

/** 逐行标注是否在围栏代码块内、以及该围栏的语言。 */
export function fenceMap(lines) {
  const out = new Array(lines.length);
  let open = null;
  for (let i = 0; i < lines.length; i++) {
    const m = /^\s*(`{3,}|~{3,})\s*([\w+-]*)/.exec(lines[i]);
    if (open === null) {
      if (m) {
        open = { char: m[1][0], len: m[1].length, lang: (m[2] || '').toLowerCase() };
        out[i] = { inFence: true, lang: open.lang };
      } else {
        out[i] = { inFence: false, lang: '' };
      }
    } else {
      const closes = m && m[1][0] === open.char && m[1].length >= open.len
        && lines[i].trim().slice(m[1].length).trim() === '';
      out[i] = { inFence: true, lang: open.lang };
      if (closes) open = null;
    }
  }
  return out;
}

/** 收集一个 md 的标题 slug 集合（重复标题按 GitHub 规则加 -1/-2 后缀）。 */
export function headingSlugs(lines, fences) {
  const seen = new Map();
  const set = new Set();
  for (let i = 0; i < lines.length; i++) {
    if (fences[i].inFence) continue;
    const m = /^(#{1,6})\s+(.+?)\s*#*\s*$/.exec(lines[i]);
    if (!m) continue;
    const base = githubSlug(m[2]);
    if (!base) continue;
    const n = seen.get(base) ?? 0;
    seen.set(base, n + 1);
    set.add(n === 0 ? base : `${base}-${n}`);
  }
  return set;
}

/** 相对仓库根的 POSIX 风格路径；仓库外文件回退为绝对路径。 */
export function relPosix(abs) {
  const r = path.relative(REPO, abs);
  if (!r || r.startsWith('..') || path.isAbsolute(r)) return abs.split(path.sep).join('/');
  return r.split(path.sep).join('/');
}

/** 缓存「目标 md 的标题 slug 集合」，锚点检查用。 */
export function getSlugsFor(file, cache) {
  if (cache.has(file)) return cache.get(file);
  let slugs = null;
  if (fs.existsSync(file) && /\.md$/i.test(file)) {
    const text = fs.readFileSync(file, 'utf8');
    const lines = text.split(/\r?\n/);
    const fences = fenceMap(lines);
    slugs = headingSlugs(lines, fences);
  }
  cache.set(file, slugs);
  return slugs; // null = 文件不存在或非 md
}

/**
 * 扫描单个 md，把问题追加到 issues。
 * ctx: { scripts: Set<string>, exports: Set<string> | null, slugs: Map }
 */
export function scanFile(file, ctx, issues) {
  const rel = relPosix(file);
  const text = fs.readFileSync(file, 'utf8');
  const lines = text.split(/\r?\n/);
  const fences = fenceMap(lines);
  const add = (line, kind, message) => issues.push({ file: rel, line, kind, message });

  // ── 检查 1+2：相对链接 / 图片 / 锚点（跳过围栏代码块；行内代码不是链接）──
  for (let i = 0; i < lines.length; i++) {
    if (fences[i].inFence) continue;
    const line = lines[i].replace(/`[^`]*`/g, ' ');
    LINK_RE.lastIndex = 0;
    let m;
    while ((m = LINK_RE.exec(line))) {
      const target = m[3].replace(/^<|>$/g, '');
      if (!target || (target.startsWith('#') && target.length === 1)) continue;
      // http(s): / mailto: 等带协议的绝对地址，以及 //host 协议相对地址，都不检查
      if (/^[A-Za-z][A-Za-z0-9+.-]*:/.test(target) || target.startsWith('//')) continue;
      let rest = target;
      let anchor = '';
      const hash = rest.indexOf('#');
      if (hash >= 0) {
        anchor = safeDecode(rest.slice(hash + 1)); // #a%20b / 中文百分号编码：先解码再比对 slug
        rest = rest.slice(0, hash);
      }
      rest = safeDecode(rest.replace(/[?#].*$/, ''));
      // / 开头 = 仓库根相对（GitHub 口径）；Windows 上 path.resolve(dir, '/x') 落到盘符根，须按仓库根拼接
      const resolved = rest
        ? (rest.startsWith('/') ? path.join(REPO, rest.slice(1)) : path.resolve(path.dirname(file), rest))
        : file;
      if (!fs.existsSync(resolved)) {
        if (!isGeneratedPath(resolved)) add(i + 1, 'broken-link', `链接目标不存在：${target}`);
        continue;
      }
      if (!anchor) continue;
      const slugs = getSlugsFor(resolved, ctx.slugs);
      if (slugs && !slugs.has(anchor)) {
        add(i + 1, 'broken-anchor', `锚点不存在：${target}`);
      }
    }
  }

  // ── 检查 3：npm run <name> 是否在 package.json scripts（正文与代码块都查）──
  for (let i = 0; i < lines.length; i++) {
    NPM_RE.lastIndex = 0;
    let m;
    while ((m = NPM_RE.exec(lines[i]))) {
      const name = m[1];
      if (NPM_BUILTIN.has(name)) continue;
      if (!ctx.scripts.has(name)) {
        add(i + 1, 'npm-script', `npm run ${name}：package.json scripts 里没有 "${name}"`);
      }
    }
  }

  // ── 检查 4：ts/js 代码块里 import { X } from 'cesiumgpu' 的符号是否在导出基线 ──
  // 整块拼接后全局匹配（命名导入可跨多行）；先去注释，防 `// import { … }` 示例误报。
  const checkImportBlock = (bodyStart, bodyEnd) => {
    const code = stripComments(lines.slice(bodyStart, bodyEnd).join('\n'));
    MULTILINE_IMPORT_RE.lastIndex = 0;
    let m;
    while ((m = MULTILINE_IMPORT_RE.exec(code))) {
      const lineNo = bodyStart + lineAt(code, m.index);
      for (const rawSpec of m[1].split(',')) {
        let sym = rawSpec.trim();
        if (!sym) continue;
        if (/^type\s/.test(sym)) sym = sym.slice(5).trim();
        sym = sym.split(/\s+as\s+/)[0].trim();
        if (!sym) continue;
        if (ctx.exports && !ctx.exports.has(sym)) {
          add(lineNo, 'import-symbol', `import { ${sym} } from 'cesiumgpu'：基线导出里没有 "${sym}"`);
        }
      }
    }
  };
  // 无条件跟踪全部围栏开/闭（与 fenceMap 完全一致）：外层 4 反引号 markdown 块里演示的
  // ```ts 示例不是真实代码块；仅当块语言是 ts/js 时才检查导入
  let openFence = null; // { char, len, lang, start }（start = 围栏开始行的 0 基索引）
  for (let i = 0; i < lines.length; i++) {
    const mF = /^\s*(`{3,}|~{3,})\s*([\w+-]*)/.exec(lines[i]);
    if (openFence === null) {
      if (mF) {
        openFence = { char: mF[1][0], len: mF[1].length, lang: (mF[2] || '').toLowerCase(), start: i };
      }
    } else if (mF && mF[1][0] === openFence.char && mF[1].length >= openFence.len
      && lines[i].trim().slice(mF[1].length).trim() === '') {
      if (IMPORT_LANGS.test(openFence.lang)) checkImportBlock(openFence.start + 1, i);
      openFence = null;
    }
  }
  if (openFence !== null && IMPORT_LANGS.test(openFence.lang)) {
    checkImportBlock(openFence.start + 1, lines.length); // 未闭合块按文件尾收口
  }

  // ── 检查 5：仓库路径引用（正文与代码块；先剔除链接目标避免与检查 1 双报）──
  for (let i = 0; i < lines.length; i++) {
    // 剔除链接目标（正则与 LINK_RE 一致：含 <...> 与可选标题），避免与检查 1 双报
    const line = lines[i].replace(/\]\(\s*(?:<[^>]*>|[^)\s]+)(?:\s+["'][^"']*["'])?\s*\)/g, ')');
    PATH_RE.lastIndex = 0;
    let m;
    while ((m = PATH_RE.exec(line))) {
      let p = m[1].replace(/[.\/]+$/, '');
      if (!EXT_WHITELIST.test(p)) continue;
      if (p.includes('..')) continue;
      const abs = path.join(REPO, p);
      if (!fs.existsSync(abs) && !isGeneratedPath(abs)) {
        add(i + 1, 'repo-path', `仓库路径不存在：${p}`);
      }
    }
  }
}

/** 递归收集目录下的 md（跳过 SCAN_SKIP_DIRS 与隐藏目录）。 */
export function collectMarkdown(dir, out) {
  let entries;
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch (err) {
    throw new Error(`无法读取目录 ${dir}：${err && err.message}`);
  }
  for (const ent of entries) {
    if (ent.name.startsWith('.')) continue;
    const abs = path.join(dir, ent.name);
    if (ent.isDirectory()) {
      if (!SCAN_SKIP_DIRS.has(ent.name)) collectMarkdown(abs, out);
    } else if (ent.isFile() && /\.md$/i.test(ent.name)) {
      out.push(abs);
    }
  }
}

/** 一次性加载仓库级事实：package.json scripts 与导出基线；inject.baselinePath 可注入基线路径（测试用，缺省仓库基线）。 */
export function loadContext(inject = {}) {
  const pkg = JSON.parse(fs.readFileSync(PKG, 'utf8'));
  const scripts = new Set(Object.keys((pkg && pkg.scripts) || {}));
  const baselineFile = inject.baselinePath || BASELINE;
  let exportsSet = null;
  if (fs.existsSync(baselineFile)) {
    const baseline = JSON.parse(fs.readFileSync(baselineFile, 'utf8'));
    const entries = Array.isArray(baseline.exports) ? baseline.exports : [];
    exportsSet = new Set(entries.map((e) => (typeof e === 'string' ? e : e && e.name)).filter(Boolean));
  }
  return { scripts, exports: exportsSet, baselineMissing: exportsSet === null, baselinePath: baselineFile, slugs: new Map() };
}

/** 单条放行判定（file 精确匹配 + 可选 kind + 可选消息子串）。 */
function matchesEntry(e, issue) {
  return e.file === issue.file
    && (!e.kind || e.kind === issue.kind)
    && (!e.match || issue.message.includes(e.match));
}

/**
 * 应用放行清单。返回：
 *   issues          过滤后的真实问题
 *   allowlistHits   每条放行条目的命中数（file/kind/match/hits）
 *   staleAllowlist  0 命中、且 file 在本次扫描范围内的条目（提示已过时、修文后可删）
 */
export function applyAllowlist(rawIssues, scannedFiles, entries = ALLOWLIST) {
  const scanned = new Set(scannedFiles);
  const allowlistHits = entries.map((e) => ({
    file: e.file,
    kind: e.kind || '(any)',
    match: e.match || '(any)',
    hits: 0,
  }));
  const issues = [];
  for (const issue of rawIssues) {
    const idx = entries.findIndex((e) => matchesEntry(e, issue));
    if (idx < 0) issues.push(issue);
    else allowlistHits[idx].hits += 1;
  }
  const staleAllowlist = allowlistHits.filter((h) => h.hits === 0 && scanned.has(h.file));
  return { issues, allowlistHits, staleAllowlist };
}

/** 解析 CLI 参数：--strict / --json / 其余为待检查路径。 */
export function parseArgs(argv) {
  const known = new Set(['--strict', '--json']);
  const flags = argv.filter((a) => a.startsWith('--'));
  const unknown = flags.filter((a) => !known.has(a));
  if (unknown.length) throw new Error(`未知参数：${unknown.join(' ')}`);
  return {
    strict: flags.includes('--strict'),
    json: flags.includes('--json'),
    paths: argv.filter((a) => !a.startsWith('--')),
  };
}

/** 执行检查并把问题过滤掉 ALLOWLIST；返回结构化结果（不打印、不退出）。 */
export function runCheck(argv = [], cwd = process.cwd(), inject = {}) {
  const opts = parseArgs(argv);
  const ctx = loadContext(inject);
  const errors = [];
  if (ctx.baselineMissing) errors.push(`导出基线缺失（${relPosix(ctx.baselinePath)}）：import-symbol 检查跳过`);
  const roots = (opts.paths.length ? opts.paths : ['.']).map((p) => path.resolve(cwd, p));
  const files = [];
  for (const root of roots) {
    if (!fs.existsSync(root)) throw new Error(`检查目标不存在：${root}`);
    if (fs.statSync(root).isDirectory()) collectMarkdown(root, files);
    else if (/\.md$/i.test(root)) files.push(root);
    else throw new Error(`只接受 .md 文件或目录：${root}`);
  }
  const unique = [...new Set(files)].sort();
  const raw = [];
  for (const f of unique) scanFile(f, ctx, raw);
  const { issues, allowlistHits, staleAllowlist } = applyAllowlist(raw, unique.map(relPosix));
  const byKind = {};
  for (const it of issues) byKind[it.kind] = (byKind[it.kind] || 0) + 1;
  return {
    ok: issues.length === 0 && errors.length === 0, // 内部异常（如基线缺失）也不能算 ok
    files: unique.length,
    issues,
    counts: { total: issues.length, byKind },
    allowlistHits,
    staleAllowlist,
    errors,
    strict: opts.strict,
    json: opts.json,
  };
}

/** CLI 薄包装：打印结果并返回退出码（0 通过 / strict 有问题 1 / 内部异常 2）。 */
export function main(argv = process.argv.slice(2), cwd = process.cwd(), inject = {}) {
  try {
    const res = runCheck(argv, cwd, inject);
    if (res.json) {
      process.stdout.write(`${JSON.stringify({ ok: res.ok, files: res.files, issues: res.issues, counts: res.counts, allowlistHits: res.allowlistHits, staleAllowlist: res.staleAllowlist, errors: res.errors }, null, 2)}\n`);
    } else {
      for (const it of res.issues) process.stdout.write(`${it.file}:${it.line} ${it.kind} ${it.message}\n`);
      const mode = res.strict ? 'strict' : '非 strict：仅提示';
      process.stdout.write(`\n检查 ${res.files} 个文档，发现 ${res.issues.length} 个问题（${mode}）\n`);
      for (const h of res.allowlistHits) {
        if (h.hits > 0) process.stdout.write(`放行命中 ${h.hits} 次：${h.file} ${h.kind} ${h.match}\n`);
      }
      for (const s of res.staleAllowlist) process.stdout.write(`放行条目 0 命中（修文后可删）：${s.file} ${s.kind} ${s.match}\n`);
    }
    for (const e of res.errors) process.stderr.write(`docs-check 内部异常：${e}\n`);
    if (res.errors.length) return 2;
    if (res.ok) return 0;
    return res.strict ? 1 : 0;
  } catch (err) {
    process.stderr.write(`docs-check 内部错误：${(err && err.stack) || err}\n`);
    return 2;
  }
}

const invokedDirectly = Boolean(process.argv[1])
  && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;
if (invokedDirectly) process.exit(main());
