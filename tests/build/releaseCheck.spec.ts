/**
 * releaseCheck.spec.ts —— 发布前一致性门禁（scripts/release-check.mjs）的验收测试。
 *
 * 四组覆盖：
 * ① SemVer 解析与优先级比较（含预发布、前导零）；
 * ② CHANGELOG 段解析与「空模板」判定；
 * ③ 反例成对出现：一致的夹具全绿，每种破坏只让对应检查项变红（证明检查器不是空转）；
 * ④ 真实仓库：package.json / package-lock.json / CHANGELOG 三处版本一致，`release:check` 脚本已登记。
 *    （不把 tag 作为常驻断言：发布后 main 继续前进时 tag 不在 HEAD 属正常，tag 检查只在发布前由
 *    `npm run release:check` 人工触发。）
 */
import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  checkTags,
  checkVersions,
  compareSemver,
  parseChangelog,
  parseSemver,
  unreleasedHasEntries,
} from '../../scripts/release-check.mjs';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const read = (p: string) => readFileSync(resolve(REPO, p), 'utf8');
const failedIds = (findings: Array<{ id: string; level: string }>) => findings.filter((f) => f.level === 'fail').map((f) => f.id);

const TEMPLATE = '### Added\n\n### Changed\n\n### Fixed\n\n';

/** 一致的夹具：Unreleased 空模板 + 已定格的 [version] 段 + 更早的 [0.1.0] 段。 */
function changelog(opts: { version?: string; date?: string; body?: string; unreleased?: string; newer?: string } = {}) {
  const version = opts.version ?? '0.2.0';
  const date = opts.date === undefined ? '2026-12-24' : opts.date;
  const newer = opts.newer ? `## [${opts.newer}] - 2026-12-30\n\n### Added\n\n- newer\n\n` : '';
  return [
    '# 更新日志', '',
    '## [Unreleased]', '',
    opts.unreleased ?? TEMPLATE,
    newer + `## [${version}]${date ? ` - ${date}` : ''}`, '',
    opts.body ?? '### Added\n\n- something\n',
    '## [0.1.0] - 2026-12-20', '', '### Added', '', '- first', '',
  ].join('\n');
}

const GOOD = { pkgVersion: '0.2.0', lockVersion: '0.2.0', lockRootVersion: '0.2.0', changelog: changelog() };
const HEAD = 'c'.repeat(40);
const OLD = 'a'.repeat(40);
const TAGS_OK = { version: '0.2.0', head: HEAD, tags: [{ name: 'v0.1.0', commit: OLD }], isAncestor: () => true };

describe('① SemVer 解析与比较', () => {
  it('接受合法版本，拒绝非法版本', () => {
    expect(parseSemver('0.2.0')?.major).toBe(0);
    expect(parseSemver(' 1.2.3-rc.1+build.5 ')?.pre).toEqual(['rc', '1']); // 前后空白容忍、tag 的 v 前缀不容忍
    for (const bad of ['', '0.1', '01.2.3', '1.2.3-', 'v1.2.3', '1.2.3.4', '1.2.3-01', 'x.y.z', undefined]) {
      expect(parseSemver(bad as string), String(bad)).toBeNull();
    }
  });

  it('优先级：数值比较、无预发布更高、预发布按标识符比较', () => {
    const v = (s: string) => parseSemver(s)!;
    expect(compareSemver(v('0.1.0'), v('0.2.0'))).toBeLessThan(0);
    expect(compareSemver(v('0.9.0'), v('0.10.0'))).toBeLessThan(0);
    expect(compareSemver(v('0.2.0'), v('0.2.0'))).toBe(0);
    expect(compareSemver(v('1.0.0-alpha'), v('1.0.0'))).toBeLessThan(0);
    expect(compareSemver(v('1.0.0-alpha'), v('1.0.0-alpha.1'))).toBeLessThan(0);
    expect(compareSemver(v('1.0.0-alpha.1'), v('1.0.0-beta'))).toBeLessThan(0);
    expect(compareSemver(v('1.0.0-beta.2'), v('1.0.0-beta.11'))).toBeLessThan(0);
    expect(compareSemver(v('1.0.0-rc.1'), v('1.0.0'))).toBeLessThan(0);
    // build 元数据不参与比较
    expect(compareSemver(v('1.0.0+b1'), v('1.0.0'))).toBe(0);
  });
});

describe('② CHANGELOG 解析与空模板判定', () => {
  it('识别 Unreleased 段与按 SemVer 降序的版本段', () => {
    const parsed = parseChangelog(changelog({ newer: '0.3.0' }));
    expect(parsed.unreleased?.line).toBe(3);
    expect(parsed.versions.map((s) => s.name)).toEqual(['0.3.0', '0.2.0', '0.1.0']);
    expect(parsed.versions[1].date).toBe('2026-12-24');
  });

  it('空模板 = 没有条目；标题 / 空行 / HTML 注释不算条目', () => {
    expect(unreleasedHasEntries(TEMPLATE.split('\n'))).toBe(false);
    expect(unreleasedHasEntries(['', '<!-- 占位 -->', '# 说明', '   '])).toBe(false);
    expect(unreleasedHasEntries(['### Added', '', '- 新东西'])).toBe(true);
    expect(unreleasedHasEntries(['```', 'code', '```'])).toBe(true);
  });
});

describe('③ 版本一致性（checkVersions）', () => {
  it('一致的夹具四项全绿', () => {
    const findings = checkVersions(GOOD);
    expect(failedIds(findings)).toEqual([]);
    expect(findings.map((f) => f.id)).toEqual(['R1a', 'R1b', 'R1c', 'R1d']);
  });

  it.each([
    ['package.json 版本非法', { pkgVersion: '0.1' }, ['R1a']],
    ['lock 顶层版本不同步', { lockVersion: '0.1.9' }, ['R1b']],
    ['lock packages[""] 版本不同步', { lockRootVersion: '0.1.9' }, ['R1b']],
    ['CHANGELOG 缺该版本段', { pkgVersion: '0.2.1', lockVersion: '0.2.1', lockRootVersion: '0.2.1' }, ['R1c']],
    ['版本段没带日期', { changelog: changelog({ date: '' }) }, ['R1c']],
    ['版本段日期非法', { changelog: changelog({ date: '2026-13-40' }) }, ['R1c']],
    ['版本段为空', { changelog: changelog({ body: '### Added\n\n' }) }, ['R1c']],
    ['CHANGELOG 有更高的版本段', { changelog: changelog({ newer: '0.3.0' }) }, ['R1c']],
    ['Unreleased 仍有条目', { changelog: changelog({ unreleased: '### Added\n\n- 还没定格\n' }) }, ['R1d']],
    ['缺少 Unreleased 段', { changelog: changelog().replace('## [Unreleased]', '## [无]') }, ['R1d']],
  ])('反例「%s」只让 %j 变红', (_name, patch, expected) => {
    expect(failedIds(checkVersions({ ...GOOD, ...patch }))).toEqual(expected);
  });
});

describe('③ tag 一致性（checkTags）', () => {
  it('发布前：上一个 tag 是祖先、v<version> 尚未创建 → 全绿且给出提示', () => {
    const findings = checkTags(TAGS_OK);
    expect(failedIds(findings)).toEqual([]);
    expect(findings.find((f) => f.id === 'R2c')?.level).toBe('info');
  });

  it('打完 tag：v<version> 指向 HEAD → 全绿', () => {
    const findings = checkTags({ ...TAGS_OK, tags: [...TAGS_OK.tags, { name: 'v0.2.0', commit: HEAD }] });
    expect(failedIds(findings)).toEqual([]);
    expect(findings.find((f) => f.id === 'R2c')?.level).toBe('pass');
  });

  it('tag 不在 HEAD、tag 名不带 v、存在更高 tag、上一个 tag 不是祖先 → 各自变红', () => {
    const at = (name: string, commit: string) => ({ ...TAGS_OK, tags: [...TAGS_OK.tags, { name, commit }] });
    expect(failedIds(checkTags(at('v0.2.0', OLD)))).toEqual(['R2c']);
    expect(failedIds(checkTags(at('0.2.0', HEAD)))).toEqual(['R2c']);
    expect(failedIds(checkTags(at('v0.3.0', HEAD)))).toEqual(['R2a']);
    expect(failedIds(checkTags({ ...TAGS_OK, isAncestor: () => false }))).toEqual(['R2b']);
    // 非版本 tag（release-draft）不参与判断
    expect(failedIds(checkTags(at('release-draft', OLD)))).toEqual([]);
  });

  it('预发布：rc.0 不是更高版本，正式版 1.0.0 才是；首次发布没有旧 tag 属正常', () => {
    const rc = { ...TAGS_OK, version: '1.0.0-rc.1', tags: [{ name: 'v1.0.0-rc.0', commit: OLD }] };
    expect(failedIds(checkTags(rc))).toEqual([]);
    expect(failedIds(checkTags({ ...rc, tags: [...rc.tags, { name: 'v1.0.0', commit: OLD }] }))).toEqual(['R2a']);
    const first = checkTags({ ...TAGS_OK, tags: [] });
    expect(failedIds(first)).toEqual([]);
    expect(first.find((f) => f.id === 'R2b')?.level).toBe('info');
  });
});

describe('④ 真实仓库', () => {
  const pkg = JSON.parse(read('package.json'));
  const lock = JSON.parse(read('package-lock.json'));

  it('package.json / package-lock.json / CHANGELOG 三处版本一致，且 CHANGELOG 已定格', () => {
    const findings = checkVersions({
      pkgVersion: pkg.version,
      lockVersion: lock.version,
      lockRootVersion: lock.packages[''].version,
      changelog: read('CHANGELOG.md'),
    });
    expect(findings.filter((f) => f.level === 'fail')).toEqual([]);
  });

  it('release:check 脚本已登记并指向 scripts/release-check.mjs', () => {
    expect(pkg.scripts['release:check']).toBe('node scripts/release-check.mjs');
    expect(existsSync(resolve(REPO, 'scripts/release-check.mjs'))).toBe(true);
  });
});
