/**
 * api-surface/lib.mjs —— 导出面快照与比对的纯逻辑（供 snapshot.mjs 与单测共用）。
 *
 * 用 TypeScript Compiler API 静态解析入口的导出面，不做运行时 import：
 * - `export * from` 由 checker.getExportsOfModule 展开；
 * - `export { x as y }` 用 getAliasedSymbol 展开到真实声明；
 * - fingerprint = 符号类型结构文本的 sha256 前 16 位；结构文本由 serialize.mjs 生成
 *   （Merkle 摘要组合：成员/签名/静态侧/枚举值/命名空间成员都展开，环记 cyc）。
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import { createSerializer, symbolKind } from './serialize.mjs';

export const SCHEMA_VERSION = 1;
export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

const posix = (p) => p.split(path.sep).join('/');
const byName = (a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0);

export function hashType(typeText) {
  return crypto.createHash('sha256').update(typeText, 'utf8').digest('hex').slice(0, 16);
}

export function findTsconfig(startDir) {
  let dir = path.resolve(startDir);
  for (;;) {
    const candidate = path.join(dir, 'tsconfig.json');
    if (fs.existsSync(candidate)) return candidate;
    const parent = path.dirname(dir);
    if (parent === dir) return undefined;
    dir = parent;
  }
}

/**
 * 解析编译选项；同时返回 baseDir（tsconfig 所在目录或入口目录）。
 * typeRoots 显式补默认值——否则 TS 会用 host 的当前目录推导，cwd 漂移会带出假差异。
 */
function compilerOptionsFor(entry, tsconfigPath) {
  const found = tsconfigPath ? path.resolve(tsconfigPath) : findTsconfig(path.dirname(entry));
  if (found) {
    if (!fs.existsSync(found)) throw new Error(`tsconfig 不存在：${found}`);
    const read = ts.readConfigFile(found, ts.sys.readFile);
    if (read.error) {
      const msg = ts.flattenDiagnosticMessageText(read.error.messageText, '\n');
      throw new Error(`无法读取 tsconfig：${found}\n${msg}`);
    }
    const parsed = ts.parseJsonConfigFileContent(read.config, ts.sys, path.dirname(found));
    const options = parsed.options;
    if (!options.typeRoots) {
      options.typeRoots = [path.join(path.dirname(found), 'node_modules', '@types')];
    }
    return { options, baseDir: path.dirname(found) };
  }
  const baseDir = path.dirname(path.resolve(entry));
  return {
    options: {
      target: ts.ScriptTarget.ES2020,
      module: ts.ModuleKind.ESNext,
      moduleResolution: ts.ModuleResolutionKind.Bundler,
      strict: true,
      skipLibCheck: true,
      noEmit: true,
      typeRoots: [path.join(baseDir, 'node_modules', '@types')],
    },
    baseDir,
  };
}

/**
 * 解析入口模块的导出面。返回 { schemaVersion, entry, tsVersion, generatedAt, exportCount, exports, unknown }。
 * exports 每项 { name, kind, file, line, fingerprint }，按 name 排序；
 * 拿不到声明或类型指纹的符号进 unknown（带 reason），不静默丢弃。
 */
export function collectSurface({ entry, tsconfig } = {}) {
  const entryPath = path.resolve(entry ?? path.join(ROOT, 'src', 'index.ts'));
  if (!fs.existsSync(entryPath)) throw new Error(`入口不存在：${entryPath}`);

  const { options, baseDir } = compilerOptionsFor(entryPath, tsconfig);
  // 编译 host 的 getCurrentDirectory 钉在 baseDir：type directive / 相对解析与 cwd 无关
  const host = ts.createCompilerHost(options);
  host.getCurrentDirectory = () => baseDir;
  const program = ts.createProgram({ rootNames: [entryPath], options, host });
  const checker = program.getTypeChecker();
  const sourceFile = program.getSourceFile(entryPath);
  if (!sourceFile) throw new Error(`Program 未包含入口：${entryPath}`);
  const moduleSymbol = checker.getSymbolAtLocation(sourceFile);
  if (!moduleSymbol) throw new Error(`入口不是模块：${entryPath}`);

  const serial = createSerializer(checker, ROOT);
  const exportsList = [];
  const unknown = [];
  for (const exported of checker.getExportsOfModule(moduleSymbol)) {
    const name = exported.getName();
    let target = exported;
    try {
      if (exported.flags & ts.SymbolFlags.Alias) target = checker.getAliasedSymbol(exported);
    } catch (err) {
      unknown.push({ name, reason: 'alias 展开失败：' + (err && err.message ? err.message : err) });
      continue;
    }
    const kind = symbolKind(target);
    const decl = target.getDeclarations() ? target.getDeclarations()[0] : undefined;
    if (!decl) {
      unknown.push({ name, kind, reason: '拿不到声明节点' });
      continue;
    }
    let fingerprint;
    try {
      fingerprint = hashType(serial.symbolText(target, kind));
    } catch (err) {
      unknown.push({ name, kind, reason: '类型指纹失败：' + (err && err.message ? err.message : err) });
      continue;
    }
    const declFile = decl.getSourceFile();
    const line = declFile.getLineAndCharacterOfPosition(decl.getStart()).line + 1;
    exportsList.push({
      name,
      kind,
      file: posix(path.relative(ROOT, declFile.fileName)),
      line,
      fingerprint,
    });
  }
  exportsList.sort(byName);
  unknown.sort(byName);
  return {
    schemaVersion: SCHEMA_VERSION,
    entry: posix(path.relative(ROOT, entryPath)) || posix(entryPath),
    tsVersion: ts.version,
    generatedAt: new Date().toISOString(),
    exportCount: exportsList.length,
    exports: exportsList,
    unknown,
  };
}

/** 纯 diff：按 name 对齐，指纹或 kind 变化记为 changed。 */
export function diffExports(baseline, current) {
  const base = new Map((baseline || []).map((e) => [e.name, e]));
  const cur = new Map((current || []).map((e) => [e.name, e]));
  const added = [];
  const removed = [];
  const changed = [];
  for (const [name, e] of cur) {
    const b = base.get(name);
    if (!b) {
      added.push(e);
    } else if (b.fingerprint !== e.fingerprint || b.kind !== e.kind) {
      changed.push({
        name,
        kind: e.kind,
        beforeKind: b.kind,
        file: e.file,
        line: e.line,
        before: b.fingerprint,
        after: e.fingerprint,
      });
    }
  }
  for (const [name, b] of base) if (!cur.has(name)) removed.push(b);
  added.sort(byName);
  removed.sort(byName);
  changed.sort(byName);
  return { added, removed, changed };
}

/** 三组 + 计数的人类可读报告。新增 / 移除 / 变化用 + - ~ 前缀。 */
export function formatReport(diff, meta = {}) {
  const lines = [];
  lines.push('API surface report');
  lines.push(`  baseline: ${meta.baselineLabel ?? '(memory)'} — ${meta.baselineTotal ?? '?'} exports`);
  lines.push(`  current : ${meta.currentLabel ?? '(memory)'} — ${meta.currentTotal ?? '?'} exports`);
  lines.push('');
  lines.push(`Added (${diff.added.length}):`);
  for (const e of diff.added) lines.push(`  + ${e.name} [${e.kind}] ${e.file}:${e.line}`);
  lines.push(`Removed (${diff.removed.length}):`);
  for (const e of diff.removed) lines.push(`  - ${e.name} [${e.kind}] ${e.file}:${e.line}`);
  lines.push(`Changed (${diff.changed.length}):`);
  for (const e of diff.changed) {
    const kind = e.kind === e.beforeKind ? `[${e.kind}]` : `[${e.beforeKind} → ${e.kind}]`;
    lines.push(`  ~ ${e.name} ${kind} (${e.before} → ${e.after})`);
  }
  if (meta.unknownTotal) {
    const names = (meta.unknownNames || []).join(', ');
    lines.push('');
    lines.push(`Unknown symbols (${meta.unknownTotal}, not compared): ${names}`);
  }
  lines.push('');
  lines.push(`summary: +${diff.added.length} -${diff.removed.length} ~${diff.changed.length}, ${meta.baselineTotal ?? '?'} → ${meta.currentTotal ?? '?'} exports`);
  return lines.join('\n') + '\n';
}

export function loadSnapshot(file) {
  const p = path.resolve(file);
  let data;
  try {
    data = JSON.parse(fs.readFileSync(p, 'utf8'));
  } catch (err) {
    throw new Error(`无法读取基线快照 ${p}：${err && err.message ? err.message : err}`);
  }
  if (!data || !Array.isArray(data.exports)) throw new Error(`基线快照格式错误（缺 exports 数组）：${p}`);
  return data;
}

export function writeSnapshot(snapshot, file) {
  const p = path.resolve(file);
  fs.mkdirSync(path.dirname(p), { recursive: true });
  fs.writeFileSync(p, JSON.stringify(snapshot, null, 2) + '\n', 'utf8');
  return p;
}
