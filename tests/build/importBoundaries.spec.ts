/**
 * importBoundaries.spec.ts —— scripts/check-imports.mjs 依赖边界检查器的验收测试。
 *
 * 覆盖六组：
 * ① extractImports：静态 / import type / re-export（含 export *、export * as NS、export type * as NS）/
 *    动态 import / 裸 import 全提取；注释 / 字符串 / 模板串里的 import 字样不提取；
 *    obj.import() 属性访问不误报；多行 import 提取。
 * ② globMatch / layerOf / resolveSpecifier 单元行为（含双星通配零层匹配、.wgsl 资源导入归 asset）。
 * ③ 夹具端到端：正常依赖通过、跨层违规被抓（静态 / 动态 / import type / re-export / src 外目标归 @outside）、
 *    allow 例外生效并计数、无法解析的相对导入被报出、矩阵按层统计（含 @outside 行）。
 * ④ forbid 语法的 "!" 否定语义。
 * ⑤ loadRules 校验：非法 JSON / only 与 forbid 并存 / only 含自身 / allow 缺 reason。
 * ⑥ CLI 退出码 0/1/2 与 --matrix --json；生产规则守住真实 src（0 违规、0 无法解析、
 *    src 下每个目录都有规则分类、src 根只有 index.ts/main.ts 两个入口文件）。
 */
import { afterAll, describe, expect, it } from 'vitest';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  checkImports,
  extractImports,
  globMatch,
  layerOf,
  loadRules,
  resolveSpecifier,
} from '../../scripts/check-imports.mjs';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const CLI = join(REPO, 'scripts', 'check-imports.mjs');
const FIXTURE = join(REPO, 'tests', 'build', 'fixtures', 'imports');
const CLEAN = join(REPO, 'tests', 'build', 'fixtures', 'imports-clean');
const TMP_ROOT = join(REPO, '.omc', 'tmp');
mkdirSync(TMP_ROOT, { recursive: true });
const tmpDir = mkdtempSync(join(TMP_ROOT, 'import-boundaries-test-'));
afterAll(() => rmSync(tmpDir, { recursive: true, force: true }));

// 夹具规则：math / scene 封闭（only:[]），renderer 只许引 math；
// allow 精确指向 allowed.ts，不覆盖 cross.ts。
const FIXTURE_RULES = {
  layers: {
    math: { only: [] },
    renderer: { only: ['math'] },
    scene: { only: [] },
  },
  allow: [
    { from: 'src/math/allowed.ts', to: 'src/scene/**', reason: '测试夹具：验证 allow 例外生效' },
  ],
};

function writeRules(name, data) {
  const p = join(tmpDir, name);
  writeFileSync(p, typeof data === 'string' ? data : JSON.stringify(data, null, 2), 'utf8');
  return p;
}

function runCli(args) {
  const r = spawnSync(process.execPath, [CLI, ...args], { cwd: REPO, encoding: 'utf8' });
  return { status: r.status, stdout: r.stdout ?? '', stderr: r.stderr ?? '' };
}

describe('extractImports 解析覆盖', () => {
  it('静态 import / import type / re-export / 动态 import / 裸 import 全部提取', () => {
    const src = [
      "import { A } from './a';",
      "import type { T } from '../b';",
      "export { C } from './c';",
      "export * from './d';",
      "export async function f() { return import('./e'); }",
      "import './side-effect';",
    ].join('\n');
    expect(extractImports(src).map((x) => x.spec)).toEqual(['./a', '../b', './c', './d', './e', './side-effect']);
  });

  it('多行 import 也能提取', () => {
    const src = ['import {', '  A,', '  B,', "} from './multi';"].join('\n');
    expect(extractImports(src).map((x) => x.spec)).toEqual(['./multi']);
  });

  it('注释里的 import 字样不提取', () => {
    const src = [
      "/** JSDoc {@link import('../ghost/X').X} 不算依赖 */",
      "// import { X } from './ghost';",
      "import { A } from './real';",
    ].join('\n');
    expect(extractImports(src).map((x) => x.spec)).toEqual(['./real']);
  });

  it('export * as NS / export type * as NS 也能提取', () => {
    expect(extractImports("export * as NS from './ns';").map((x) => x.spec)).toEqual(['./ns']);
    expect(extractImports("export type * as T from './t';").map((x) => x.spec)).toEqual(['./t']);
  });

  it('字符串里的 import 不吞噬后续真实导入，行号取真实语句行', () => {
    const src = [
      'const msg = "import things from nowhere";',
      "import '../scene/Globe';",
      "import { X } from './ok';",
    ].join('\n');
    const got = extractImports(src);
    expect(got.map((x) => x.spec)).toEqual(['../scene/Globe', './ok']);
    expect(got[0].line).toBe(2);
  });

  it('字符串 / 模板串 / obj.import 不误报', () => {
    const src = [
      "const s = \"import x from './fake1';\"",
      "const t = `import('./fake2')`;",
      "const u = obj.import('./fake3');",
      "const v = foo?.import('./fake4');",
      "import('./real');",
    ].join('\n');
    expect(extractImports(src).map((x) => x.spec)).toEqual(['./real']);
  });

  it('export { ... } from 花括号内的注释（含 ; 或 }）不吞掉整条 re-export', () => {
    const withLine = [
      'export {',
      ' // 导出 A; 仅供内部',
      ' A,',
      "} from '../scene/Globe';",
    ].join('\n');
    expect(extractImports(withLine).map((x) => x.spec)).toEqual(['../scene/Globe']);
    const withBlock = [
      'export {',
      ' /* } ; */',
      ' A,',
      "} from '../scene/Globe';",
    ].join('\n');
    expect(extractImports(withBlock).map((x) => x.spec)).toEqual(['../scene/Globe']);
  });

  it('导入名 / as 别名 / 默认名都可以叫 from', () => {
    expect(extractImports("import { from, to } from '../scene/Globe';").map((x) => x.spec)).toEqual(['../scene/Globe']);
    expect(extractImports("import { x as from } from '../scene/Globe';").map((x) => x.spec)).toEqual(['../scene/Globe']);
    expect(extractImports("import from from '../scene/Globe';").map((x) => x.spec)).toEqual(['../scene/Globe']);
  });
});

describe('globMatch / layerOf / resolveSpecifier 单元行为', () => {
  it('* 只匹配单层，** 跨层，? 单字符，无通配走精确相等', () => {
    expect(globMatch('src/math/*', 'src/math/a.ts')).toBe(true);
    expect(globMatch('src/math/*', 'src/math/sub/a.ts')).toBe(false);
    expect(globMatch('src/**', 'src/math/sub/a.ts')).toBe(true);
    expect(globMatch('src/**/a.ts', 'src/a.ts')).toBe(true);
    expect(globMatch('src/**/a.ts', 'src/x/y/a.ts')).toBe(true);
    expect(globMatch('src/math/**', 'src/scene/a.ts')).toBe(false);
    expect(globMatch('src/**.ts', 'src.ts')).toBe(false);
    expect(globMatch('src/**.ts', 'src/a.ts')).toBe(true);
    expect(globMatch('**/a.ts', 'a.ts')).toBe(true);
    expect(globMatch('**/a.ts', 'x/y/a.ts')).toBe(true);
    expect(globMatch('src/a?c.ts', 'src/abc.ts')).toBe(true);
    expect(globMatch('src/math/a.ts', 'src/math/a.ts')).toBe(true);
    expect(globMatch('src/math/b.ts', 'src/math/a.ts')).toBe(false);
  });

  it('layerOf：src 下二级目录名即层名，src 根文件归 @root，src 外返回 null', () => {
    expect(layerOf('src/math/Mat4.ts')).toBe('math');
    expect(layerOf('src/index.ts')).toBe('@root');
    expect(layerOf('src/main.ts')).toBe('@root');
    expect(layerOf('tests/build/importBoundaries.spec.ts')).toBe(null);
  });

  it('resolveSpecifier：省扩展名 / .ts 直连 / 目录 index.ts / 无法解析 / 外部包', () => {
    const from = join(FIXTURE, 'src', 'math', 'self.ts');
    expect(resolveSpecifier(from, './pure').kind).toBe('internal');
    expect(resolveSpecifier(from, './pure.ts').kind).toBe('internal');
    expect(resolveSpecifier(from, '../scene').kind).toBe('internal');
    expect(resolveSpecifier(from, '../scene').abs.replace(/\\/g, '/').endsWith('src/scene/index.ts')).toBe(true);
    expect(resolveSpecifier(from, './missing').kind).toBe('unresolved');
    expect(resolveSpecifier(from, './missing').tried).toHaveLength(2);
    expect(resolveSpecifier(join(FIXTURE, 'src', 'renderer', 'asset.ts'), './shader.wgsl').kind).toBe('asset');
    expect(resolveSpecifier(from, 'three').kind).toBe('external');
  });
});

describe('checkImports 夹具端到端', () => {
  const result = checkImports({ root: FIXTURE, rules: FIXTURE_RULES });
  const froms = () => result.violations.map((v) => v.from);

  it('同层自依赖与合法跨层不报错，总量对上', () => {
    expect(froms()).not.toContain('src/math/self.ts');
    expect(froms()).not.toContain('src/renderer/mat.ts');
    expect(froms()).not.toContain('src/scene/Barrel.ts');
    expect(result.violations).toHaveLength(5);
    expect(result.files).toBe(15);
    expect(result.internalEdges).toBe(9);
  });

  it('跨层违规全部被抓：静态 / 动态 / import type / re-export', () => {
    expect(froms()).toContain('src/math/cross.ts');
    expect(froms()).toContain('src/renderer/dyn.ts');
    expect(froms()).toContain('src/renderer/kinds.ts');
    expect(froms()).toContain('src/renderer/exportFrom.ts');
    expect(result.violations.every((v) => v.rule === 'math → scene' || v.rule === 'renderer → scene' || v.rule === 'renderer → @outside')).toBe(true);
    expect(froms()).toContain('src/renderer/outside.ts');
    expect(froms()).not.toContain('src/renderer/asset.ts');
  });

  it('allow 例外生效并计数，被覆盖的导入不算违规', () => {
    expect(froms()).not.toContain('src/math/allowed.ts');
    expect(result.allowHits).toHaveLength(1);
    expect(result.allowHits[0].hits).toBe(1);
  });

  it('无法解析的相对导入被报出且不静默忽略', () => {
    expect(result.unresolved).toHaveLength(1);
    expect(result.unresolved[0].file).toBe('src/renderer/unresolved.ts');
    expect(result.unresolved[0].spec).toBe('./missing-module');
    expect(result.unresolved[0].tried).toHaveLength(2);
  });

  it('矩阵按层统计，自依赖也计入', () => {
    const cell = (f, t) => result.matrix.find((x) => x.from === f && x.to === t)?.count ?? 0;
    expect(cell('math', 'math')).toBe(1);
    expect(cell('math', 'scene')).toBe(2);
    expect(cell('renderer', 'math')).toBe(1);
    expect(cell('renderer', 'scene')).toBe(3);
    expect(cell('renderer', '@outside')).toBe(1);
    expect(cell('scene', 'scene')).toBe(1);
  });
});

describe('forbid 语法的否定语义', () => {
  it('forbid ["*","!math"] 放行同层、抓跨层', () => {
    const rules = { layers: { math: { forbid: ['*', '!math'] } } };
    const r = checkImports({ root: FIXTURE, rules });
    expect(r.violations.some((v) => v.from === 'src/math/self.ts')).toBe(false);
    expect(r.violations.filter((v) => v.from === 'src/math/cross.ts')).toHaveLength(1);
  });
});

describe('loadRules 校验', () => {
  it('非法 JSON 拒绝', () => {
    expect(() => loadRules(writeRules('bad.json', '{ not json'))).toThrow(/不是合法 JSON/);
  });

  it('only 与 forbid 并存 / only 含自身 / allow 缺 reason 全部拒绝', () => {
    expect(() => loadRules(writeRules('both.json', {
      layers: { math: { only: [], forbid: [] } },
    }))).toThrow(/only 或 forbid 之一/);
    expect(() => loadRules(writeRules('self.json', {
      layers: { math: { only: ['math'] } },
    }))).toThrow(/自依赖默认放行/);
    expect(() => loadRules(writeRules('noreason.json', {
      layers: {},
      allow: [{ from: 'a', to: 'b' }],
    }))).toThrow(/reason/);
  });
});

describe('CLI 退出码', () => {
  it('有违规 exit 1，输出文件:行号与规则名', () => {
    const rulesFile = writeRules('fixture.json', FIXTURE_RULES);
    const r = runCli(['--root', FIXTURE, '--rules', rulesFile]);
    expect(r.status).toBe(1);
    expect(r.stdout).toContain('src/math/cross.ts:2');
    expect(r.stdout).toContain('违反规则 math → scene');
    expect(r.stdout).toContain('allow 命中 1 次');
  });

  it('干净夹具 exit 0', () => {
    const rulesFile = writeRules('clean.json', { layers: { math: { only: [] } }, allow: [] });
    expect(runCli(['--root', CLEAN, '--rules', rulesFile]).status).toBe(0);
  });

  it('规则文件缺失或参数未知 → exit 2', () => {
    expect(runCli(['--root', FIXTURE, '--rules', join(tmpDir, 'nope.json')]).status).toBe(2);
    expect(runCli(['--root', FIXTURE, '--wat']).status).toBe(2);
  });

  it('--matrix --json 输出扇入扇出与矩阵', () => {
    const rulesFile = writeRules('fixture.json', FIXTURE_RULES);
    const r = runCli(['--root', FIXTURE, '--rules', rulesFile, '--matrix', '--json']);
    expect(r.status).toBe(0);
    const parsed = JSON.parse(r.stdout);
    expect(parsed.matrix.length).toBeGreaterThan(0);
    expect(parsed.fanIn.length).toBeGreaterThan(0);
    expect(parsed.fanOut.length).toBeGreaterThan(0);
  });
});

describe('生产规则守住真实 src', () => {
  const prodRules = loadRules(join(REPO, 'scripts', 'import-boundaries.json'));

  it('当前 src 0 违规、0 无法解析（这就是门禁本身）', () => {
    const r = checkImports({ root: REPO, rules: prodRules });
    expect(r.violations).toEqual([]);
    expect(r.unresolved).toEqual([]);
  });

  it('src 下每个目录都有规则分类，src 根只有 index.ts/main.ts 两个入口', () => {
    const srcEntries = readdirSync(join(REPO, 'src'), { withFileTypes: true });
    const dirs = srcEntries.filter((e) => e.isDirectory()).map((e) => e.name);
    const uncovered = dirs.filter((d) => !prodRules.layers[d]);
    expect(uncovered).toEqual([]);
    const rootTs = srcEntries.filter((e) => e.isFile() && e.name.endsWith('.ts')).map((e) => e.name).sort();
    expect(rootTs).toEqual(['index.ts', 'main.ts']);
  });

  it('真实矩阵保留两条已知事实边：math 自依赖、renderer 只依赖 math', () => {
    const r = checkImports({ root: REPO, rules: prodRules });
    const cell = (f, t) => r.matrix.find((x) => x.from === f && x.to === t)?.count ?? 0;
    expect(cell('math', 'math')).toBeGreaterThan(0);
    expect(cell('renderer', 'math')).toBeGreaterThan(0);
    expect(cell('renderer', 'scene')).toBe(0);
  });
});

