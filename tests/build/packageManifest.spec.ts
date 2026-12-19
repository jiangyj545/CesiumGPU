/**
 * packageManifest.spec.ts —— 合规与发布就绪（W1）元文件守卫。
 *
 * 真实文件即夹具（不新增 fixtures）。四组断言（设计稿 §3d）：
 * ① LICENSE：Apache-2.0 全文关键行存在、package.json license 一致、NOTICE 存在；
 * ② package.json 必需字段：发布入口（main 不再指 src/index.ts）、exports 子路径、
 *    files 白名单（public/src/tests/scripts/docs 不进 npm 包）、gitee 仓库信息、
 *    engines、scripts 关键名（docs-check 依赖的脚本名回归守卫）；
 * ③ 文档事实（动态计算，不硬编码计数）：README 指南数与 docs/guides 实际 .md 数一致、
 *    每个 ADR 编号都在 docs/guides/README.md 登记（未来 ADR 漏登记自动红）；
 * ④ CREDITS.md 分发边界与待确认清单结构未塌。
 */
import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const read = (p: string) => readFileSync(resolve(REPO, p), 'utf8');

describe('① LICENSE 与 NOTICE', () => {
  it('LICENSE 存在且为 Apache-2.0 全文', () => {
    expect(existsSync(resolve(REPO, 'LICENSE'))).toBe(true);
    const text = read('LICENSE');
    expect(text).toContain('Apache License');
    expect(text).toContain('Version 2.0, January 2004');
    expect(text).toContain('http://www.apache.org/licenses/');
    expect(text).toContain('Copyright 2026 CesiumGPU contributors');
  });

  it('package.json license 与 LICENSE / NOTICE 口径一致', () => {
    const pkg = JSON.parse(read('package.json'));
    expect(pkg.license).toBe('Apache-2.0');
    expect(existsSync(resolve(REPO, 'NOTICE'))).toBe(true);
    expect(read('NOTICE')).toContain('CesiumGPU');
  });
});

describe('② package.json 发布必需字段', () => {
  const pkg = JSON.parse(read('package.json'));

  it('基础标识字段齐全且 version 为 semver', () => {
    for (const key of ['name', 'version', 'description', 'license'] as const) {
      expect(typeof pkg[key], `字段 ${key}`).toBe('string');
      expect((pkg[key] as string).length).toBeGreaterThan(0);
    }
    expect(pkg.version).toMatch(/^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$/);
  });

  it('main 指向 UMD 产物（不再指 src/index.ts），module/types/exports 入口都在 dist-lib 下', () => {
    expect(pkg.main).toBe('dist-lib/cesiumgpu.umd.js');
    expect(pkg.main).not.toMatch(/\.ts$/);
    expect(pkg.module).toBe('dist-lib/cesiumgpu.es.mjs');
    expect(pkg.types).toBe('dist-lib/types/index.d.ts');
    const dot = pkg.exports['.'];
    expect(dot).toBeDefined();
    // ESM 产物必须 `.mjs`（Node 原生 import；无 `type: module` 时 `.js` 会被按 CJS 解析），
    // require 通道保持 UMD `.js`。
    expect(dot.import).toBe('./dist-lib/cesiumgpu.es.mjs');
    expect(dot.require).toBe('./dist-lib/cesiumgpu.umd.js');
    for (const cond of ['types', 'import', 'require'] as const) {
      expect(dot[cond]).toBeDefined();
      expect(String(dot[cond]).replace(/^\.\//, '')).toMatch(/^dist-lib\//);
    }
    expect(pkg.exports['./package.json']).toBe('./package.json');
  });

  it('files 白名单含 LICENSE/NOTICE/CREDITS.md/dist-lib，不含 public/src/tests/scripts/docs', () => {
    const files: string[] = pkg.files;
    expect(Array.isArray(files)).toBe(true);
    const include = files.filter((f) => !f.startsWith('!'));
    for (const need of ['dist-lib', 'LICENSE', 'NOTICE', 'CREDITS.md']) {
      expect(include).toContain(need);
    }
    const FORBIDDEN = ['public', 'src', 'tests', 'scripts', 'docs'];
    for (const entry of include) {
      const top = entry.replace(/\/.*$/, '');
      expect(FORBIDDEN, `files 白名单不应携带 ${entry}`).not.toContain(top);
    }
    // ** 通配只允许 sourcemap 排除项（设计 T1：map 排除项除外；实测 npm 11 生效，
    // 实际包清单断言见 scripts/check-pack.mjs 由 CI 执行）
    const wildcards = files.filter((f) => f.includes('**'));
    for (const w of wildcards) {
      expect(w).toBe('!dist-lib/**/*.map');
    }
    expect(files).toContain('!dist-lib/**/*.map');
  });

  it('仓库信息指向 gitee 主仓，engines / sideEffects 口径正确', () => {
    expect(pkg.repository.url).toContain('gitee');
    expect(pkg.homepage).toMatch(/^https:\/\//);
    expect(pkg.bugs.url).toMatch(/^https:\/\//);
    expect(pkg.engines.node).toBeDefined();
    expect(pkg.sideEffects).not.toBe(false);
  });

  it('scripts 关键名齐全（docs-check 依赖的脚本名回归守卫）', () => {
    const scripts: string[] = Object.keys(pkg.scripts);
    for (const name of ['gate', 'build:lib', 'docs:check', 'imports:check', 'api:snapshot', 'api:report', 'smoke:lib']) {
      expect(scripts).toContain(name);
    }
  });
});

describe('③ 文档事实守卫（动态计数，新增指南需同步 README 数量）', () => {
  it('README 的「N 篇主题指南」与 docs/guides 实际 .md 数一致', () => {
    const guides = readdirSync(resolve(REPO, 'docs/guides')).filter((n) => n.endsWith('.md') && n !== 'README.md');
    const n = guides.length;
    expect(n).toBeGreaterThan(0);
    expect(read('README.md')).toContain(`${n} 篇主题指南`);
  });

  it('每个 ADR 编号都在 docs/guides/README.md 登记', () => {
    const adrs = readdirSync(resolve(REPO, 'docs/decisions')).filter((n) => /^\d{4}-.*\.md$/.test(n));
    expect(adrs.length).toBeGreaterThan(0);
    const indexText = read('docs/guides/README.md');
    for (const adr of adrs) {
      const num = adr.slice(0, 4);
      expect(indexText, `ADR ${num} 未在 docs/guides/README.md 登记`).toContain(num);
    }
  });
});

describe('④ CREDITS.md 分发边界', () => {
  it('分发边界节与不随 npm 分发声明存在，待确认清单结构未塌', () => {
    const text = read('CREDITS.md');
    expect(text).toContain('分发边界');
    expect(text).toContain('不随 npm 包分发');
    expect(text).toContain('待确认清单');
  });
});
