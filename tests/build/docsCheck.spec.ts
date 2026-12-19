/**
 * docsCheck.spec.ts —— 文档一致性检查器（scripts/docs-check.mjs）的验收测试。
 *
 * 四组覆盖：
 * ① 纯函数：GitHub slug（CJK / 全角括号 / 代码块 / 重复标题）与围栏标注；
 * ② 五类反例 fixture 各自变红且 kind、行号正确；
 * ③ 反例自检：ok.md 必须 0 问题、反例必须 >0 —— 成对存在证明检查器不是空转；
 * ④ strict / --json / 内部异常的退出码语义，以及仓库真实文档 0 问题（ALLOWLIST 覆盖已知现状）。
 */
import { describe, expect, it } from 'vitest';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { fenceMap, githubSlug, headingSlugs, applyAllowlist, isGeneratedPath, main, runCheck } from '../../scripts/docs-check.mjs';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const FIX_DIR = 'tests/build/fixtures/docs';
const fixFile = (name) => `${FIX_DIR}/${name}`;

/** 压掉 main() 的 stdout/stderr 打印，让测试输出干净。 */
function quietly(fn) {
  const out = process.stdout.write;
  const err = process.stderr.write;
  process.stdout.write = () => true;
  process.stderr.write = () => true;
  try {
    return fn();
  } finally {
    process.stdout.write = out;
    process.stderr.write = err;
  }
}

const issuesOf = (res, name) => res.issues.filter((it) => it.file === fixFile(name));

describe('githubSlug / headingSlugs / fenceMap 纯函数', () => {
  it('全角括号去标点、保留 CJK、空格转 -', () =>
    expect(githubSlug('2. 姿态语义：heading / pitch / roll')).toBe('2-姿态语义heading--pitch--roll'));
  it('P0 案例与 camera.md 正文标题一致', () =>
    expect(githubSlug('8. 动态 Property（CallbackProperty）与 model / path（P0）'))
      .toBe('8-动态-propertycallbackproperty与-model--pathp0'));
  it('行内代码 / 图片 / 链接只留文字', () =>
    expect(githubSlug('使用 `npm run` 与 ![图](a.png) [文字](b.md)'))
      .toBe('使用-npm-run-与-图-文字'));
  it('重复标题加 -1/-2 后缀', () => {
    const lines = ['# 标题', '## 小节', '## 小节', '## 小节'];
    const slugs = headingSlugs(lines, fenceMap(lines));
    expect([...slugs].sort()).toEqual(['小节', '小节-1', '小节-2', '标题']);
  });
  it('围栏代码块内的 # 行不算标题', () => {
    const lines = ['```bash', '# 不是标题', '```', '## 真标题'];
    const slugs = headingSlugs(lines, fenceMap(lines));
    expect([...slugs]).toEqual(['真标题']);
  });
  it('裸下划线保留（RTC_CENTER / 96_oceanFFT），成对斜体下划线去除', () => {
    expect(githubSlug('RTC_CENTER 说明')).toBe('rtc_center-说明');
    expect(githubSlug('96_oceanFFT 页面')).toBe('96_oceanfft-页面');
    expect(githubSlug('_斜体_ 与 RTC_CENTER')).toBe('斜体-与-rtc_center');
  });
  it('行内代码内容不参与强调剥离（__init__ 的 slug 是 __init__ 而非 init）', () => {
    expect(githubSlug('`__init__`')).toBe('__init__');
    expect(githubSlug('使用 `npm run` 与 ![图](a.png) [文字](b.md)'))
      .toBe('使用-npm-run-与-图-文字');
  });
});

describe('五类反例 fixture 各自变红', () => {
  it('broken-link：相对链接与图片目标缺失', () => {
    const issues = issuesOf(runCheck([fixFile('broken-link.md')], REPO), 'broken-link.md');
    expect(issues.map((i) => i.kind)).toEqual(['broken-link', 'broken-link']);
    expect(issues.map((i) => i.line)).toEqual([3, 5]);
    expect(issues[0].message).toContain('./missing-target.md');
    expect(issues[1].message).toContain('./missing.png');
  });


  it('broken-anchor：同文件与跨文件锚点', () => {
    const issues = issuesOf(runCheck([fixFile('broken-anchor.md')], REPO), 'broken-anchor.md');
    expect(issues.map((i) => i.kind)).toEqual(['broken-anchor', 'broken-anchor']);
    expect(issues.map((i) => i.line)).toEqual([3, 3]);
    expect(issues[0].message).toContain('#no-such-anchor-xyz');
    expect(issues[1].message).toContain('README.md#no-such-anchor-xyz2');
  });

  it('npm-script：正文与代码块都查，内置子命令放行', () => {
    const issues = issuesOf(runCheck([fixFile('broken-npm.md')], REPO), 'broken-npm.md');
    expect(issues.map((i) => i.kind)).toEqual(['npm-script', 'npm-script']);
    expect(issues.map((i) => i.line)).toEqual([3, 6]);
    expect(issues[0].message).toContain('not-a-script');
    expect(issues[1].message).toContain('definitely-missing');
    expect(issues.some((i) => i.message.includes('stop'))).toBe(false);
  });

  it('import-symbol：只查 ts/js 围栏，命名导入按符号核对基线', () => {
    const issues = issuesOf(runCheck([fixFile('broken-import.md')], REPO), 'broken-import.md');
    expect(issues.map((i) => i.kind)).toEqual(['import-symbol', 'import-symbol']);
    expect(issues.map((i) => i.line)).toEqual([4, 8]);
    expect(issues[0].message).toContain('NoSuchSymbol');
    expect(issues[1].message).toContain('SeenButNotExported');
    expect(issues.some((i) => i.message.includes('NotCheckedHere'))).toBe(false);
  });

  it('repo-path：缺失路径检出，存在 / 通配 / 占位不误报', () => {
    const issues = issuesOf(runCheck([fixFile('broken-path.md')], REPO), 'broken-path.md');
    expect(issues.map((i) => i.kind)).toEqual(['repo-path', 'repo-path']);
    expect(issues[0].message).toContain('src/no/such/dir/NoSuchFile.ts');
    expect(issues[1].message).toContain('scripts/missing-script.mjs');
  });
});

describe('第 2 轮修复的反例 fixture（多行导入 / 编码 / 根相对 / 标题链接 / 下划线）', () => {
  it('multi-line-import：跨行命名导入整块匹配，报在 import 起始行；注释掉的导入不误报', () => {
    const issues = issuesOf(runCheck([fixFile('multi-line-import.md')], REPO), 'multi-line-import.md');
    expect(issues.map((i) => i.kind)).toEqual(['import-symbol']);
    expect(issues.map((i) => i.line)).toEqual([6]);
    expect(issues[0].message).toContain('MissingSymbolA');
    expect(issues.some((i) => i.message.includes('CommentGhost') || i.message.includes('BlockGhost'))).toBe(false);
  });

  it('urlencoded：百分号编码锚点与空格文件名解码后命中，0 误报', () => {
    const res = runCheck([fixFile('urlencoded.md')], REPO);
    expect(res.issues).toEqual([]);
  });

  it('rootrel：/ 开头按仓库根解析（Windows 不落盘符根），0 误报', () => {
    const res = runCheck([fixFile('rootrel.md')], REPO);
    expect(res.issues).toEqual([]);
  });

  it('titled-link：只报 broken-link，不与 repo-path 双报（含标题内路径）', () => {
    const issues = issuesOf(runCheck([fixFile('titled-link.md')], REPO), 'titled-link.md');
    expect(issues.map((i) => i.kind)).toEqual(['broken-link', 'broken-link']);
    expect(issues.map((i) => i.line)).toEqual([3, 5]);
    expect(issues.some((i) => i.kind === 'repo-path')).toBe(false);
  });

  it('ok.md 的下划线锚点（RTC_CENTER）命中，0 问题', () => {
    const res = runCheck([fixFile('ok.md')], REPO);
    expect(res.issues).toEqual([]);
  });

  it('nested-fence：外层 4 反引号块内演示的 ts 示例不是真实代码块，不误报', () => {
    const res = runCheck([fixFile('nested-fence.md')], REPO);
    expect(res.issues).toEqual([]);
  });
});

describe('反例自检（检查器不是空转）', () => {
  it('ok.md 必须 0 问题', () => {
    const res = runCheck([fixFile('ok.md')], REPO);
    expect(res.files).toBe(1);
    expect(res.issues).toEqual([]);
    expect(res.ok).toBe(true);
  });

  it('反例目录计数与 kind 干净（14 个文档 15 条）', () => {
    const res = runCheck([FIX_DIR], REPO);
    expect(res.files).toBe(14);
    expect(res.counts.total).toBe(15);
    expect(res.counts.byKind).toEqual({
      'broken-link': 4,
      'broken-anchor': 2,
      'npm-script': 2,
      'import-symbol': 3,
      'repo-path': 2,
      'empty-doc': 1,
      'nul-bytes': 1,
    });
  });

  it('文档完整性：空文档与 NUL 字节各报一条并直接返回（2026-12-19 迁移指南被清零事故的守卫）', () => {
    const empty = issuesOf(runCheck([fixFile('empty-doc.md')], REPO), 'empty-doc.md');
    expect(empty.map((i) => i.kind)).toEqual(['empty-doc']);
    expect(empty[0].line).toBe(1);
    const nul = issuesOf(runCheck([fixFile('nul-doc.md')], REPO), 'nul-doc.md');
    expect(nul.map((i) => i.kind)).toEqual(['nul-bytes']);
    expect(nul[0].line).toBeGreaterThanOrEqual(1);
    expect(nul[0].message).toMatch(/NUL 字节/);
  });
});

describe('退出码与 --json 语义', () => {
  it('非 strict 有问题仍退 0；--strict 退 1', () => {
    expect(quietly(() => main([FIX_DIR], REPO))).toBe(0);
    expect(quietly(() => main(['--strict', FIX_DIR], REPO))).toBe(1);
  });

  it('内部异常退 2（未知参数 / 目标不存在）', () => {
    expect(quietly(() => main(['--bogus'], REPO))).toBe(2);
    expect(quietly(() => main(['no/such/dir'], REPO))).toBe(2);
  });

  it('基线缺失 → errors 非空、ok=false、--strict 退 2（注入不存在的 baselinePath，零磁盘副作用）', () => {
    const inject = { baselinePath: resolve(REPO, 'tests/build/no-such-baseline.json') };
    const res = runCheck([fixFile('ok.md')], REPO, inject);
    expect(res.files).toBe(1);
    expect(res.issues).toEqual([]);
    expect(res.errors.length).toBeGreaterThan(0);
    expect(res.ok).toBe(false);
    expect(res.errors[0]).toContain('no-such-baseline.json');
    expect(quietly(() => main(['--strict', fixFile('ok.md')], REPO, inject))).toBe(2);
  });

  it('--json 结果带 counts / allowlistHits / staleAllowlist / errors', () => {
    const res = runCheck(['--json', FIX_DIR], REPO);
    expect(res.json).toBe(true);
    expect(res.counts.total).toBe(res.issues.length);
    expect(res.counts.byKind['broken-link']).toBe(4);
    expect(Array.isArray(res.allowlistHits)).toBe(true);
    expect(Array.isArray(res.staleAllowlist)).toBe(true);
    expect(Array.isArray(res.errors)).toBe(true);
  });
});

describe('applyAllowlist：命中计数与过时提示', () => {
  it('命中条目计数、未命中保留为问题', () => {
    const raw = [
      { file: 'a.md', line: 1, kind: 'broken-link', message: '链接目标不存在：x' },
      { file: 'b.md', line: 3, kind: 'broken-link', message: '链接目标不存在：y' },
    ];
    const entries = [{ file: 'a.md', kind: 'broken-link', match: '链接目标不存在：x' }];
    const r = applyAllowlist(raw, ['a.md', 'b.md'], entries);
    expect(r.issues).toEqual([raw[1]]);
    expect(r.allowlistHits.map((h) => h.hits)).toEqual([1]);
    expect(r.staleAllowlist).toEqual([]);
  });

  it('0 命中且 file 被扫描过 → stale；file 未被扫描 → 不算 stale', () => {
    const entries = [
      { file: 'a.md', kind: 'repo-path', match: 'src/gone.ts' },
      { file: 'other.md', kind: 'repo-path', match: 'src/gone2.ts' },
    ];
    const r = applyAllowlist([], ['a.md'], entries);
    expect(r.issues).toEqual([]);
    expect(r.allowlistHits.map((h) => h.hits)).toEqual([0, 0]);
    expect(r.staleAllowlist.length).toBe(1);
    expect(r.staleAllowlist[0].file).toBe('a.md');
  });
});

describe('isGeneratedPath：gitignored 生成产物豁免（本地与干净检出一致）', () => {
  it('docs/api/ 下文件豁免；同前缀非生成目录不豁免', () => {
    expect(isGeneratedPath(resolve(REPO, 'docs/api/index.html'))).toBe(true);
    expect(isGeneratedPath(resolve(REPO, 'docs/api'))).toBe(true);
    expect(isGeneratedPath(resolve(REPO, 'docs/api-extra/index.html'))).toBe(false);
    expect(isGeneratedPath(resolve(REPO, 'docs/guides/missing.md'))).toBe(false);
  });
});

describe('仓库真实文档', () => {
  it('ALLOWLIST 过滤后 0 问题（已知历史现状见脚本内注释）', () => {
    const res = runCheck([], REPO);
    expect(res.files).toBeGreaterThanOrEqual(29);
    expect(res.issues).toEqual([]);
    expect(res.ok).toBe(true);
  });

  it('放行条目全部命中，无过时（0 命中）条目', () => {
    const res = runCheck([], REPO);
    expect(res.allowlistHits.length).toBeGreaterThan(0);
    expect(res.allowlistHits.every((h) => h.hits > 0)).toBe(true);
    expect(res.staleAllowlist).toEqual([]);
  });
});
