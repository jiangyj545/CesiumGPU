/**
 * exportSurface.spec.ts —— 导出面快照 / 变更报告工具（scripts/api-surface/）的验收测试。
 *
 * 六组覆盖：
 * ① diffExports 纯函数：新增 / 移除 / 签名变化三种检出；
 * ② 夹具端到端：对 tests/build/fixtures/api-surface/ 的副本跑 CLI snapshot，再做十类类型可见改动
 *    （删导出+加类、接口加成员、类实例成员改型、类加静态成员、方法参数/返回类型、别名目标扩、
 *    枚举改值、命名空间成员改值、泛型约束改型、第 7 层成员改型），report 必须分别报出；
 * ③ 真实 src/index.ts：关键符号齐全且导出数 ≥ 300；
 * ④ cwd 无关性：同一入口在仓库根与仓库外目录各跑一次快照，exports 逐字节相同；
 * ⑤ 枚举加成员（隔离用例）与只改方法体（类型不可见，必须 0 变化）；
 * ⑥ 内存守卫：子进程 --max-old-space-size=1024 跑真实入口快照必须成功且耗时受控。
 */
import { afterAll, describe, expect, it } from 'vitest';
import { spawnSync } from 'node:child_process';
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';
import { collectSurface, diffExports } from '../../scripts/api-surface/lib.mjs';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const CLI = join(REPO, 'scripts', 'api-surface', 'snapshot.mjs');
const FIXTURE_SRC = join(REPO, 'tests', 'build', 'fixtures', 'api-surface');
const TMP_ROOT = join(REPO, '.omc', 'tmp');
mkdirSync(TMP_ROOT, { recursive: true });
const tmpDir = mkdtempSync(join(TMP_ROOT, 'api-surface-test-'));
afterAll(() => rmSync(tmpDir, { recursive: true, force: true }));

function runCli(args: string[], cwd: string = REPO) {
  const r = spawnSync(process.execPath, [CLI, ...args], { cwd, encoding: 'utf8' });
  return { status: r.status, stdout: r.stdout ?? '', stderr: r.stderr ?? '' };
}

const entryOf = (name: string, kind = 'function', fingerprint = '0123456789abcdef') => ({
  name,
  kind,
  file: 'src/fixture.ts',
  line: 1,
  fingerprint,
});

describe('diffExports 纯函数', () => {
  const alpha = entryOf('alpha');
  const beta = entryOf('beta');

  it('检出新增导出', () => {
    const diff = diffExports([alpha], [alpha, beta]);
    expect(diff.added.map((e) => e.name)).toEqual(['beta']);
    expect(diff.removed).toEqual([]);
    expect(diff.changed).toEqual([]);
  });

  it('检出移除导出', () => {
    const diff = diffExports([alpha, beta], [alpha]);
    expect(diff.removed.map((e) => e.name)).toEqual(['beta']);
    expect(diff.added).toEqual([]);
    expect(diff.changed).toEqual([]);
  });

  it('检出签名指纹变化（名字不变）', () => {
    const changed = { ...alpha, fingerprint: 'fedcba9876543210' };
    const diff = diffExports([alpha], [changed]);
    expect(diff.changed.map((e) => e.name)).toEqual(['alpha']);
    expect(diff.changed[0].before).toBe(alpha.fingerprint);
    expect(diff.changed[0].after).toBe(changed.fingerprint);
    expect(diff.added).toEqual([]);
    expect(diff.removed).toEqual([]);
  });

  it('检出 kind 变化，且完全相同时三组为空', () => {
    const kindChanged = { ...alpha, kind: 'class' };
    expect(diffExports([alpha], [kindChanged]).changed.map((e) => e.name)).toEqual(['alpha']);
    const same = diffExports([alpha, beta], [beta, alpha]);
    expect(same).toEqual({ added: [], removed: [], changed: [] });
  });
});

describe('夹具端到端：snapshot 后加类 / 删函数 / 改签名', () => {
  it('快照 → 无变化报告 → 十类改动分别检出', () => {
    const workDir = join(tmpDir, 'fixture-work');
    cpSync(FIXTURE_SRC, workDir, { recursive: true });
    const entry = join(workDir, 'fixture-index.ts');
    const base = join(tmpDir, 'snap1.json');

    // ① 首次快照：七个导出，unknown 为空
    const snapRun = runCli(['snapshot', '--entry', entry, '--out', base]);
    expect(snapRun.status, snapRun.stderr).toBe(0);
    const snapshot = JSON.parse(readFileSync(base, 'utf8'));
    expect(snapshot.exports.map((e: { name: string }) => e.name)).toEqual([
      'Box',
      'Deep1',
      'Deep2',
      'Deep3',
      'Deep4',
      'Deep5',
      'Deep6',
      'Deep7',
      'Level',
      'Mode',
      'RATIO',
      'Shape',
      'Sub',
      'calcSomething',
      'genericPick',
      'greet',
      'takeDeep',
      'version',
    ]);
    const kinds = Object.fromEntries(
      snapshot.exports.map((e: { name: string; kind: string }) => [e.name, e.kind]),
    );
    expect(kinds).toMatchObject({
      Box: 'class',
      Deep1: 'interface',
      Deep7: 'interface',
      Level: 'enum',
      Mode: 'type',
      RATIO: 'const',
      Shape: 'interface',
      Sub: 'namespace',
      calcSomething: 'function',
      greet: 'function',
      genericPick: 'function',
      takeDeep: 'function',
      version: 'const',
    });
    expect(snapshot.unknown).toEqual([]);
    expect(snapshot.exportCount).toBe(18);

    // ② 同一份快照自比：三组全空、退出码 0
    const clean = runCli(['report', '--baseline', base, '--entry', entry]);
    expect(clean.status, clean.stderr).toBe(0);
    expect(clean.stdout).toContain('Added (0):');
    expect(clean.stdout).toContain('Removed (0):');
    expect(clean.stdout).toContain('Changed (0):');
    expect(clean.stdout).toContain('summary: +0 -0 ~0, 18 → 18 exports');

    // ③ 检测矩阵（十类类型可见改动）：删导出+加类、接口加成员、类实例成员改型、类加静态成员、
    //    方法参数/返回类型、别名目标扩、枚举改值、命名空间成员改值、泛型约束改型、第 7 层成员改型
    const indexFile = join(workDir, 'fixture-index.ts');
    const indexText = readFileSync(indexFile, 'utf8');
    writeFileSync(
      indexFile,
      indexText
        .replace("export { greet, Box } from './impl';\n", "export { Box } from './impl';\n")
        .concat('\nexport class ExtraBox {\n  value = 1;\n}\n'),
      'utf8',
    );
    const implText = readFileSync(join(workDir, 'impl.ts'), 'utf8');
    writeFileSync(
      join(workDir, 'impl.ts'),
      implText
        .replace('  size: number;\n', '  size: number;\n  label: string;\n')
        .replace('value: number = 1;', "value: string = 'one';")
        .replace("static tag = 'box';", "static tag = 'box';\n  static count = 3;")
        .replace('make(): string {', 'make(times: number): string {'),
      'utf8',
    );
    const impl2Text = readFileSync(join(workDir, 'impl2.ts'), 'utf8');
    writeFileSync(
      join(workDir, 'impl2.ts'),
      impl2Text
        .replace('(a: number, b: number): number', '(a: string, b: string): string')
        .replace("'fast' | 'safe'", "'fast' | 'safe' | 'slow'")
        .replace('High = 2,', 'High = 9,')
        .replace('export const inner = 1;', 'export const inner = 2;')
        .replace('T extends { id: number }', 'T extends { pk: string }')
        .replace('interface Deep7 { leaf: number; }', 'interface Deep7 { leaf: string; }'),
      'utf8',
    );

    const report = runCli(['report', '--baseline', base, '--entry', entry]);
    expect(report.status, report.stderr).toBe(0);
    expect(report.stdout).toContain('+ ExtraBox [class]');
    expect(report.stdout).toContain('- greet [function]');
    expect(report.stdout).toContain('~ Shape [interface] (');
    expect(report.stdout).toContain('~ Box [class] (');
    expect(report.stdout).toContain('~ calcSomething [function] (');
    expect(report.stdout).toContain('~ Mode [type] (');
    expect(report.stdout).toContain('~ Level [enum] (');
    expect(report.stdout).toContain('~ Sub [namespace] (');
    expect(report.stdout).toContain('~ genericPick [function] (');
    expect(report.stdout).toContain('~ Deep1 [interface] (');
    expect(report.stdout).toContain('~ Deep7 [interface] (');
    expect(report.stdout).toContain('~ takeDeep [function] (');
    expect(report.stdout).toContain('summary: +1 -1 ~15, 18 → 18 exports');

    // ④ --strict 预留开关：存在 removed 时退出码 1
    const strict = runCli(['report', '--baseline', base, '--entry', entry, '--strict']);
    expect(strict.status).toBe(1);
    expect(strict.stderr).toContain('--strict');
  }, 120_000);
});

describe('真实 src/index.ts 导出面', () => {
  it('包含 Viewer / Scene / Cartesian3 / SplatData，且导出数 ≥ 300', () => {
    const snapshot = collectSurface({ entry: join(REPO, 'src', 'index.ts') });
    const names = new Set(snapshot.exports.map((e: { name: string }) => e.name));
    for (const name of ['Viewer', 'Scene', 'Cartesian3', 'SplatData']) {
      expect(names.has(name), `导出面缺 ${name}`).toBe(true);
    }
    expect(snapshot.exports.length).toBeGreaterThanOrEqual(300);
    expect(snapshot.unknown, JSON.stringify(snapshot.unknown)).toHaveLength(0);
  }, 120_000);
});

describe('cwd 无关性（修复点：指纹不随 cwd 漂移）', () => {
  it('真实入口在仓库根与仓库外目录各跑一次快照，exports 逐字节相同', () => {
    const entry = join(REPO, 'src', 'index.ts');
    const outRoot = join(tmpDir, 'cwd-root.json');
    const outAway = join(tmpDir, 'cwd-away.json');
    const away = mkdtempSync(join(tmpdir(), 'api-surface-away-'));
    // cwd 真的传进去了：仓库外目录必须不在仓库路径之下
    expect(away.startsWith(REPO), `夹具目录 ${away} 不应在仓库内`).toBe(false);
    // 跨盘符时 relative 返回绝对路径、同盘符时以 .. 开头，两种都表示在仓库外
    const relAway = relative(REPO, away);
    expect(relAway.startsWith('..') || isAbsolute(relAway), '仓库外目录相对仓库必须落在仓库外').toBe(true);
    const rootRun = runCli(['snapshot', '--entry', entry, '--out', outRoot], REPO);
    expect(rootRun.status, rootRun.stderr).toBe(0);
    const awayRun = runCli(['snapshot', '--entry', entry, '--out', outAway], away);
    expect(awayRun.status, awayRun.stderr).toBe(0);
    const strip = (file: string) => {
      const data = JSON.parse(readFileSync(file, 'utf8'));
      delete (data as { generatedAt?: string }).generatedAt;
      return JSON.stringify(data);
    };
    expect(strip(outAway), 'cwd 漂移带出指纹差异').toBe(strip(outRoot));
  }, 180_000);
});

describe('枚举成员添加（隔离用例，复审 MEDIUM）', () => {
  it('只给 enum 加成员 → report 报出 ~ Level', () => {
    const workDir = join(tmpDir, 'enum-work');
    cpSync(FIXTURE_SRC, workDir, { recursive: true });
    const entry = join(workDir, 'fixture-index.ts');
    const base = join(tmpDir, 'enum-base.json');
    const s1 = runCli(['snapshot', '--entry', entry, '--out', base]);
    expect(s1.status, s1.stderr).toBe(0);
    const impl2File = join(workDir, 'impl2.ts');
    const text = readFileSync(impl2File, 'utf8');
    writeFileSync(impl2File, text.replace('  High = 2,', '  High = 2,\n  Mid = 5,'), 'utf8');
    const rep = runCli(['report', '--baseline', base, '--entry', entry]);
    expect(rep.status, rep.stderr).toBe(0);
    expect(rep.stdout).toContain('~ Level [enum] (');
    expect(rep.stdout).toContain('summary: +0 -0 ~1, 18 → 18 exports');
  }, 60_000);
});

describe('只改方法体（类型不可见，必须 0 变化）', () => {
  it('calcSomething 方法体 a+b → a-b → report 报 Changed (0)', () => {
    const workDir = join(tmpDir, 'body-work');
    cpSync(FIXTURE_SRC, workDir, { recursive: true });
    const entry = join(workDir, 'fixture-index.ts');
    const base = join(tmpDir, 'body-base.json');
    const s1 = runCli(['snapshot', '--entry', entry, '--out', base]);
    expect(s1.status, s1.stderr).toBe(0);
    const impl2File = join(workDir, 'impl2.ts');
    const text = readFileSync(impl2File, 'utf8');
    writeFileSync(impl2File, text.replace('return a + b;', 'return a - b;'), 'utf8');
    const rep = runCli(['report', '--baseline', base, '--entry', entry]);
    expect(rep.status, rep.stderr).toBe(0);
    expect(rep.stdout).toContain('Changed (0):');
    expect(rep.stdout).toContain('summary: +0 -0 ~0, 18 → 18 exports');
  }, 60_000);
});

describe('内存守卫（HIGH 修复回归：1GB 堆上限）', () => {
  it('子进程 --max-old-space-size=1024 跑真实入口快照必须成功', () => {
    const out = join(tmpDir, 'mem-guard.json');
    const t0 = Date.now();
    const r = spawnSync(
      process.execPath,
      ['--max-old-space-size=1024', CLI, 'snapshot', '--entry', join(REPO, 'src', 'index.ts'), '--out', out],
      { cwd: REPO, encoding: 'utf8' },
    );
    const sec = (Date.now() - t0) / 1000;
    expect(r.status, r.stderr.slice(0, 4000)).toBe(0);
    const snap = JSON.parse(readFileSync(out, 'utf8'));
    expect(snap.exports.length).toBeGreaterThanOrEqual(300);
    expect(snap.unknown).toHaveLength(0);
    expect(sec, `快照耗时 ${sec}s 应 < 20s（1024MB 堆）`).toBeLessThan(20);
  }, 60_000);
});
