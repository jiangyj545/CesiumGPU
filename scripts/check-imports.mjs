#!/usr/bin/env node
/**
 * check-imports.mjs —— src/ 目录间 import 依赖边界检查器（零依赖，只用 Node 标准库）。
 *
 * 目的：把「谁能 import 谁」从口头约定变成可执行门禁。规则文件（默认
 * scripts/import-boundaries.json）描述每个目录禁止依赖的目标目录；allow 清单存放
 * 已存在的例外（每条必须带 reason），检查时报告命中数，让技术债可见。
 *
 * 覆盖的写法：静态 `import x from '...'`、`import type {...} from '...'`、裸
 * `import '...'`、`export ... from`（含 `export *`、`export * as NS`、`export type * as NS`）、
 * 动态 `import('...')`。用轻量词法扫描提取：字符串 / 模板串 / 注释里的 import 字样不参与，
 * `obj.import()` 这类属性访问不误报；静态 import 的 from 子句不得跨分号。
 * 相对路径解析到真实 .ts 按层检查；`.wgsl`/`.json` 等资源导入记为 asset（不参与层规则、
 * 不报无法解析）；解析到 src 之外的真实文件归虚拟层 `@outside`（受 only/forbid 拦截）；
 * 解析不到真实文件时按「无法解析」报出，不静默忽略。路径匹配支持 * / ** / ? 通配。
 *
 * 已知边界：模板串 ${} 插值内的 import 不提取；`import x = require()` 不支持；只扫描
 * `*.ts`（含 .d.ts），不扫描测试文件（tests/ 不在 src 下）。
 *
 * 规则形状（默认 scripts/import-boundaries.json）：
 *   layers.<层名>.only      目标层白名单；未列出的目标层即违规（同层自依赖恒放行）
 *   layers.<层名>.forbid    显式禁止列表，支持 "!" 否定（与 only 二选一）
 *   allow[{from,to,reason}] 文件级例外（glob 匹配路径，reason 必填）
 *
 * 用法：
 *   node scripts/check-imports.mjs                   检查（默认 root=仓库根，rules=同目录 json）
 *   node scripts/check-imports.mjs --matrix          打印层间依赖矩阵 TSV（from → to → count）
 *   node scripts/check-imports.mjs --matrix --json   同上，JSON（含扇入/扇出）
 *   node scripts/check-imports.mjs --json            违规的结构化输出
 *   node scripts/check-imports.mjs --root <dir> --rules <file>
 * 退出码：0 无违规；1 有违规或无法解析的导入；2 内部异常（参数/规则文件/读盘失败）。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT_ROOT = path.resolve(HERE, '..');
export const DEFAULT_RULES_PATH = path.join(HERE, 'import-boundaries.json');

// 轻量词法扫描：区分代码 / 单双引号字符串 / 模板串 / 注释；静态 import 的 from 子句
// 不得跨分号，避免字符串里的 import 字样吞噬后续真实导入。
const WORD_RE = /[A-Za-z_$][\w$]*/y;

function skipQuoted(text, i, quote) {
  let k = i + 1;
  while (k < text.length) {
    const c = text[k];
    if (c === '\\') { k += 2; continue; }
    if (c === quote) return k + 1;
    if (c === '\n' && quote !== '`') return k; // 单双引号未闭合：停在该行尾
    k += 1;
  }
  return text.length;
}

function skipTemplate(text, i) {
  return skipQuoted(text, i, '`');
}

function skipSpaceAndComments(text, i) {
  let k = i;
  while (k < text.length) {
    const c = text[k];
    if (c === ' ' || c === '\t' || c === '\r' || c === '\n') { k += 1; continue; }
    if (c === '/' && text[k + 1] === '/') { while (k < text.length && text[k] !== '\n') k += 1; continue; }
    if (c === '/' && text[k + 1] === '*') {
      k += 2;
      while (k < text.length && !(text[k] === '*' && text[k + 1] === '/')) k += 1;
      k = Math.min(k + 2, text.length);
      continue;
    }
    return k;
  }
  return k;
}

function readWordAt(text, i) {
  WORD_RE.lastIndex = i;
  const m = WORD_RE.exec(text);
  return m ? m[0] : '';
}

/** 读引号字符串，返回 { spec, end }（end 为闭引号之后）；不是字符串返回 null。 */
function readSpecifierAt(text, i) {
  const k = skipSpaceAndComments(text, i);
  const quote = text[k];
  if (quote !== "'" && quote !== '"') return null;
  const end = skipQuoted(text, k, quote);
  if (end <= k + 1 || text[end - 1] !== quote) return null;
  return { spec: text.slice(k + 1, end - 1), end };
}

/** i 位于 import 语句体内：扫描到 from + 字符串才认；遇分号或未闭合引号即放弃；花括号内的 from 是导入名，不是 from 子句。 */
function parseStaticFrom(text, i) {
  let k = i;
  let braceDepth = 0;
  while (k < text.length) {
    k = skipSpaceAndComments(text, k);
    if (k >= text.length) return null;
    const c = text[k];
    if (c === ';') return null;
    if (c === "'" || c === '"' || c === '`') return null;
    if (c === '{') { braceDepth += 1; k += 1; continue; }
    if (c === '}') { braceDepth = Math.max(0, braceDepth - 1); k += 1; continue; }
    if (/[A-Za-z_$]/.test(c)) {
      const word = readWordAt(text, k);
      const after = k + word.length;
      if (word === 'from' && braceDepth === 0) {
        const hit = readSpecifierAt(text, after);
        if (hit) return hit;
      }
      k = after;
      continue;
    }
    k += 1;
  }
  return null;
}

/** i 位于 export 关键字之后：处理 * / * as NS / { ... } / type 前缀。 */
function parseReexport(text, i) {
  let k = skipSpaceAndComments(text, i);
  if (readWordAt(text, k) === 'type') k = skipSpaceAndComments(text, k + 4);
  const c = text[k];
  if (c === '*') {
    k = skipSpaceAndComments(text, k + 1);
    if (readWordAt(text, k) === 'as') {
      k = skipSpaceAndComments(text, k + 2);
      k += readWordAt(text, k).length;
      k = skipSpaceAndComments(text, k);
    }
    if (readWordAt(text, k) !== 'from') return null;
    return readSpecifierAt(text, k + 4);
  }
  if (c === '{') {
    k += 1;
    while (k < text.length) {
      const ch = text[k];
      if (ch === '}') { k += 1; break; }
      if (ch === '/' && (text[k + 1] === '/' || text[k + 1] === '*')) { k = skipSpaceAndComments(text, k); continue; }
      if (ch === "'" || ch === '"') { k = skipQuoted(text, k, ch); continue; }
      if (ch === '`') { k = skipTemplate(text, k); continue; }
      if (ch === ';') return null;
      k += 1;
    }
    k = skipSpaceAndComments(text, k);
    if (readWordAt(text, k) !== 'from') return null;
    return readSpecifierAt(text, k + 4);
  }
  return null;
}

/** obj.import(...) / foo?.import(...) 的前一个非空白字符是点号 → 属性访问，不是语言关键字。 */
function isPropertyAccess(text, keywordIndex) {
  let k = keywordIndex - 1;
  while (k >= 0) {
    const c = text[k];
    if (c === ' ' || c === '\t' || c === '\r' || c === '\n') { k -= 1; continue; }
    return c === '.';
  }
  return false;
}

/**
 * 提取一个源文件里的所有依赖规范说明符，附带行号（1 基，取 import/export 关键字所在行）。
 * 覆盖：静态 import、import type、裸 import、export ... from（含 export * / * as NS /
 * type * as NS）、动态 import('...')。字符串 / 模板串 / 注释内容不参与；
 * obj.import() 这类属性访问不误报；静态 import 的 from 子句不得跨分号。
 * 已知边界：模板串 ${} 插值内的 import 不提取；import x = require() 不支持。
 */
export function extractImports(source) {
  const text = String(source);
  const out = [];
  let i = 0;
  while (i < text.length) {
    const c = text[i];
    if (c === '/' && text[i + 1] === '/') { while (i < text.length && text[i] !== '\n') i += 1; continue; }
    if (c === '/' && text[i + 1] === '*') {
      i += 2;
      while (i < text.length && !(text[i] === '*' && text[i + 1] === '/')) i += 1;
      i = Math.min(i + 2, text.length);
      continue;
    }
    if (c === "'" || c === '"') { i = skipQuoted(text, i, c); continue; }
    if (c === '`') { i = skipTemplate(text, i); continue; }
    if (!/[A-Za-z_$]/.test(c)) { i += 1; continue; }
    const word = readWordAt(text, i);
    const keywordAt = i;
    const afterKeyword = skipSpaceAndComments(text, i + word.length);
    if ((word === 'import' || word === 'export') && !isPropertyAccess(text, i)) {
      let hit = null;
      if (word === 'import') {
        const next = text[afterKeyword];
        if (next === '(') hit = readSpecifierAt(text, afterKeyword + 1);
        else if (next === "'" || next === '"') hit = readSpecifierAt(text, afterKeyword);
        else if (next !== '.') hit = parseStaticFrom(text, afterKeyword);
      } else {
        hit = parseReexport(text, afterKeyword);
      }
      if (hit) {
        let line = 1;
        for (let k = 0; k < keywordAt; k += 1) if (text.charCodeAt(k) === 10) line += 1;
        out.push({ spec: hit.spec, line });
        i = hit.end;
        continue;
      }
    }
    i += word.length || 1;
  }
  return out;
}
/** 相对规范说明符解析：.ts → internal；存在但非 .ts → asset（vite assetsInclude）；外部包 → external；解析不到 → unresolved。 */
export function resolveSpecifier(fromFile, spec) {
  if (typeof spec !== 'string' || spec.length === 0) return { kind: 'external', spec };
  if (!spec.startsWith('.')) return { kind: 'external', spec };
  const base = path.resolve(path.dirname(fromFile), spec);
  // 直连真实文件：.ts 视为源码依赖；其它扩展名（.wgsl/.json 等 vite assetsInclude）记 asset
  try {
    if (fs.statSync(base).isFile()) {
      return base.endsWith('.ts') ? { kind: 'internal', abs: base } : { kind: 'asset', abs: base };
    }
  } catch {
    // 不存在，继续按扩展名候选解析
  }
  const candidates = [`${base}.ts`, path.join(base, 'index.ts')];
  for (const candidate of candidates) {
    try {
      if (fs.statSync(candidate).isFile()) return { kind: 'internal', abs: candidate };
    } catch {
      // 该候选不存在，继续尝试下一个
    }
  }
  return { kind: 'unresolved', spec, tried: candidates };
}

/** 把 * / ** / ? 通配转成正则并做整串匹配（标准 glob 语义：星双星可匹配零层中间目录）。 */
export function globToRegExp(pattern) {
  let re = '^';
  let i = 0;
  while (i < pattern.length) {
    if (i === 0 && pattern.startsWith('**/')) { re += '(?:.*/)?'; i += 3; continue; }
    if (pattern.startsWith('/**/', i)) { re += '/(?:.*/)?'; i += 4; continue; }
    if (pattern.startsWith('/**', i) && i + 3 === pattern.length) { re += '(?:/.*)?'; i += 3; continue; }
    const c = pattern[i];
    if (c === '*') {
      if (pattern[i + 1] === '*') { re += '.*'; i += 2; } else { re += '[^/]*'; i += 1; }
    } else if (c === '?') {
      re += '[^/]';
      i += 1;
    } else {
      re += c.replace(/[.+^${}()|[\]\\]/g, '\\$&');
      i += 1;
    }
  }
  return new RegExp(`${re}$`);
}

export function globMatch(pattern, value) {
  if (typeof pattern !== 'string' || typeof value !== 'string') return false;
  if (pattern === value) return true;
  if (!pattern.includes('*') && !pattern.includes('?')) return false;
  return globToRegExp(pattern).test(value);
}

function isForbidden(targetLayer, forbid) {
  let positive = false;
  let negative = false;
  for (const raw of forbid) {
    const neg = raw.startsWith('!');
    const body = neg ? raw.slice(1) : raw;
    if (!globMatch(body, targetLayer)) continue;
    if (neg) negative = true;
    else positive = true;
  }
  return positive && !negative;
}

/** src/math/Mat4.ts → math；src/index.ts → @root；src 之外 → null（调用方归 @outside 虚拟层）。 */
export function layerOf(relFile) {
  const parts = relFile.split('/');
  if (parts[0] !== 'src') return null;
  return parts.length >= 3 ? parts[1] : '@root';
}

export function relativePath(root, abs) {
  return path.relative(root, abs).split(path.sep).join('/');
}

function collectFiles(root) {
  const srcDir = path.join(root, 'src');
  if (!fs.existsSync(srcDir)) throw new Error(`找不到 src 目录：${srcDir}`);
  const files = [];
  const walk = (dir) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const p = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(p);
      else if (entry.isFile() && entry.name.endsWith('.ts')) files.push(p);
    }
  };
  walk(srcDir);
  return files.sort();
}

/**
 * 核心检查。root 下必须有 src/；rules 形如
 * { layers: { math: { only: [] } }, allow: [{ from, to, reason }] }（only 与 forbid 二选一）。
 * 解析到 src 之外的真实文件归虚拟层 @outside；.wgsl/.json 等资源导入（asset）跳过层规则。
 * 返回的文件路径均为相对 root 的 POSIX 路径。
 */
export function checkImports({ root = DEFAULT_ROOT, rules = {} } = {}) {
  const layers = rules.layers ?? {};
  const allow = Array.isArray(rules.allow) ? rules.allow : [];
  const allowHits = allow.map(() => 0);
  const files = collectFiles(root);
  const imports = [];
  const violations = [];
  const unresolved = [];
  const matrix = new Map();
  let internalEdges = 0;

  for (const abs of files) {
    const fromRel = relativePath(root, abs);
    const fromLayer = layerOf(fromRel);
    const source = fs.readFileSync(abs, 'utf8');
    for (const { spec, line } of extractImports(source)) {
      const resolved = resolveSpecifier(abs, spec);
      if (resolved.kind === 'unresolved') {
        unresolved.push({ file: fromRel, line, spec, tried: resolved.tried.map((t) => relativePath(root, t)) });
        continue;
      }
      if (resolved.kind !== 'internal') continue;
      const toRel = relativePath(root, resolved.abs);
      // src 之外的真实文件 → 虚拟层 @outside：进矩阵、受 only/forbid 拦截，不静默放过
      const toLayer = layerOf(toRel) ?? '@outside';
      const key = `${fromLayer}>${toLayer}`;
      const cell = matrix.get(key) ?? { from: fromLayer, to: toLayer, count: 0 };
      cell.count += 1;
      matrix.set(key, cell);
      internalEdges += 1;
      imports.push({ from: fromRel, to: toRel, line, spec });

      const config = layers[fromLayer];
      if (!config || toLayer === fromLayer) continue;
      const forbids = Array.isArray(config.only)
        ? !config.only.includes(toLayer)
        : isForbidden(toLayer, config.forbid);
      if (!forbids) continue;

      const allowedIndex = allow.findIndex((entry) =>
        globMatch(entry.from, fromRel) && globMatch(entry.to, toRel));
      if (allowedIndex >= 0) {
        allowHits[allowedIndex] += 1;
        continue;
      }
      violations.push({ from: fromRel, to: toRel, line, spec, rule: `${fromLayer} → ${toLayer}` });
    }
  }

  const matrixRows = [...matrix.values()]
    .sort((a, b) => a.from.localeCompare(b.from) || a.to.localeCompare(b.to));

  return {
    root,
    files: files.length,
    internalEdges,
    imports,
    unresolved,
    violations,
    allowHits: allow.map((entry, i) => ({
      from: entry.from,
      to: entry.to,
      reason: entry.reason ?? '',
      hits: allowHits[i],
    })),
    matrix: matrixRows,
  };
}

/** 读取并校验规则文件；形状不对直接抛错（由 CLI 转成退出码 2）。 */
export function loadRules(file = DEFAULT_RULES_PATH) {
  const raw = fs.readFileSync(file, 'utf8');
  let data;
  try {
    data = JSON.parse(raw);
  } catch (err) {
    throw new Error(`规则文件不是合法 JSON：${file}（${err.message}）`);
  }
  const layers = data.layers ?? {};
  if (typeof layers !== 'object' || Array.isArray(layers)) throw new Error('layers 必须是对象');
  for (const [name, config] of Object.entries(layers)) {
    const hasOnly = config && Array.isArray(config.only);
    const hasForbid = config && Array.isArray(config.forbid);
    if (hasOnly === hasForbid) {
      throw new Error(`layers.${name} 必须且只能配置 only 或 forbid 之一`);
    }
    const list = hasOnly ? config.only : config.forbid;
    if (!list.every((x) => typeof x === 'string')) {
      throw new Error(`layers.${name} 的 only / forbid 必须是字符串数组`);
    }
    if (hasOnly && config.only.includes(name)) {
      throw new Error(`layers.${name}.only 不应包含自身（自依赖默认放行）`);
    }
  }
  const allow = data.allow ?? [];
  if (!Array.isArray(allow)) throw new Error('allow 必须是数组');
  allow.forEach((entry, i) => {
    if (!entry || typeof entry.from !== 'string' || typeof entry.to !== 'string') {
      throw new Error(`allow[${i}] 需要字符串字段 from / to`);
    }
    if (typeof entry.reason !== 'string' || entry.reason.trim() === '') {
      throw new Error(`allow[${i}] 缺少非空 reason（例外必须写明理由）`);
    }
  });
  return { layers, allow };
}

function fanBreakdown(matrix) {
  const fanOut = new Map();
  const fanIn = new Map();
  for (const row of matrix) {
    fanOut.set(row.from, (fanOut.get(row.from) ?? 0) + row.count);
    fanIn.set(row.to, (fanIn.get(row.to) ?? 0) + row.count);
  }
  const toSorted = (m) => [...m.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([layer, count]) => ({ layer, count }));
  return { fanOut: toSorted(fanOut), fanIn: toSorted(fanIn) };
}

function parseArgs(argv) {
  const opts = { root: DEFAULT_ROOT, rules: DEFAULT_RULES_PATH, json: false, matrix: false, help: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--json') opts.json = true;
    else if (arg === '--matrix') opts.matrix = true;
    else if (arg === '--help' || arg === '-h') opts.help = true;
    else if (arg === '--root' || arg === '--rules') {
      const value = argv[i + 1];
      if (!value || value.startsWith('--')) throw new Error(`${arg} 缺少参数值`);
      opts[arg.slice(2)] = path.resolve(value);
      i += 1;
    } else {
      throw new Error(`未知参数：${arg}`);
    }
  }
  return opts;
}

function printMatrix(result, json) {
  if (json) {
    const { fanOut, fanIn } = fanBreakdown(result.matrix);
    process.stdout.write(`${JSON.stringify({
      root: result.root,
      files: result.files,
      internalEdges: result.internalEdges,
      matrix: result.matrix,
      fanOut,
      fanIn,
    }, null, 2)}\n`);
    return;
  }
  for (const row of result.matrix) process.stdout.write(`${row.from}\t${row.to}\t${row.count}\n`);
}

function printReport(result, json) {
  const staleAllow = result.allowHits.filter((entry) => entry.hits === 0);
  if (json) {
    process.stdout.write(`${JSON.stringify({
      root: result.root,
      files: result.files,
      internalEdges: result.internalEdges,
      violations: result.violations,
      unresolved: result.unresolved,
      allowHits: result.allowHits,
      staleAllow,
    }, null, 2)}\n`);
    return;
  }
  for (const v of result.violations) {
    process.stdout.write(`${v.from}:${v.line} ${v.from} → ${v.to}（违反规则 ${v.rule}）\n`);
  }
  for (const u of result.unresolved) {
    process.stdout.write(`${u.file}:${u.line} 无法解析 '${u.spec}' → ${u.tried.join(' | ')}\n`);
  }
  const hitCount = result.allowHits.reduce((sum, entry) => sum + entry.hits, 0);
  process.stdout.write(`allow 命中 ${hitCount} 次（${result.allowHits.filter((e) => e.hits > 0).length}/${result.allowHits.length} 条生效）\n`);
  for (const entry of result.allowHits) {
    if (entry.hits > 0) process.stdout.write(`  · ${entry.from} → ${entry.to}：${entry.hits} 次（${entry.reason}）\n`);
    else process.stdout.write(`  · 未命中（可删除）：${entry.from} → ${entry.to}\n`);
  }
  const bad = result.violations.length + result.unresolved.length;
  process.stdout.write(`扫描 ${result.files} 个文件、${result.internalEdges} 条内部依赖：` +
    `${result.violations.length} 条违规、${result.unresolved.length} 条无法解析、${staleAllow.length} 条 allow 未命中\n`);
  process.stdout.write(bad === 0 ? '通过\n' : '失败\n');
}

export function main(argv = process.argv.slice(2)) {
  let opts;
  try {
    opts = parseArgs(argv);
  } catch (err) {
    process.stderr.write(`参数错误：${err.message}\n`);
    return 2;
  }
  if (opts.help) {
    process.stdout.write('用法：node scripts/check-imports.mjs [--matrix] [--json] [--root <dir>] [--rules <file>]\n');
    return 0;
  }
  try {
    const rules = loadRules(opts.rules);
    const result = checkImports({ root: opts.root, rules });
    if (opts.matrix) {
      printMatrix(result, opts.json);
      return 0;
    }
    printReport(result, opts.json);
    return result.violations.length > 0 || result.unresolved.length > 0 ? 1 : 0;
  } catch (err) {
    process.stderr.write(`内部异常：${err && err.message ? err.message : String(err)}\n`);
    return 2;
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  process.exitCode = main();
}
