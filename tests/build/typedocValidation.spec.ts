/**
 * typedocValidation.spec.ts —— API 文档链路「坏链接必须失败」的验收测试。
 *
 * 背景：typedoc 的 validation.invalidLink 开着也只发 warning（退出码 0）；
 * typedoc.json 开启 treatValidationWarningsAsErrors 后，validate 阶段的
 * validationWarning（坏 {@link}）才以非 0（4 = ValidationError）退出；
 * 缺注释 / 未知 block tag 等 convert/render 期普通警告仍是 warn 不拦。
 *
 * 三组覆盖：
 * ① typedoc.json 配置断言（防被改回 warn）：treatValidationWarningsAsErrors
 *    必须为 true；treatWarningsAsErrors 不为 true（普通警告保持 warn）；
 *    validation.invalidLink 未被显式关闭（默认开，显式 false = 放宽）。
 * ② 好链接 fixture → 退出码 0（对照，证明拦截来自坏链接而非无关警告）。
 * ③ 坏链接 fixture（{@link NoSuchSymbol}）→ 直接证明：一旦出现坏 {@link}，
 *    本链路以非 0 退出（输出含 "Failed to resolve link" 文案）。
 *
 * fixture 的 typedoc.json 从仓库 typedoc.json 读取校验开关（不写死），与 ①
 * 联动：配置改回 false 时三组一起失败。fixture 不依赖仓库 src；
 * 临时目录 mkdtemp(os.tmpdir())，try/finally 清理。
 */
import { describe, expect, it } from 'vitest';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const TYPEDOC_BIN = join(REPO, 'node_modules', 'typedoc', 'bin', 'typedoc');
const repoCfg = JSON.parse(readFileSync(join(REPO, 'typedoc.json'), 'utf8'));

const FIXTURE_TSCONFIG = JSON.stringify({
  compilerOptions: {
    target: 'ES2022',
    module: 'ESNext',
    moduleResolution: 'Bundler',
    strict: true,
    skipLibCheck: true,
  },
  include: ['index.ts'],
});

/** 搭一个最小 typedoc 工程（index.ts + tsconfig + 配置），执行 fn 后清理临时目录。 */
function withFixture<T>(indexTs: string, fn: (configPath: string) => T): T {
  const dir = mkdtempSync(join(tmpdir(), 'typedoc-validation-'));
  try {
    writeFileSync(join(dir, 'index.ts'), indexTs, 'utf8');
    writeFileSync(join(dir, 'tsconfig.json'), FIXTURE_TSCONFIG, 'utf8');
    const configPath = join(dir, 'typedoc.json');
    writeFileSync(
      configPath,
      JSON.stringify({
        entryPoints: ['index.ts'],
        out: 'api',
        readme: 'none',
        name: 'typedoc-validation-fixture',
        logLevel: 'Warn',
        // 校验开关取自仓库 typedoc.json——配置改回 false 时 fixture 行为随之退化。
        treatWarningsAsErrors: repoCfg.treatWarningsAsErrors,
        treatValidationWarningsAsErrors: repoCfg.treatValidationWarningsAsErrors,
      }),
      'utf8',
    );
    return fn(configPath);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function runTypedoc(configPath: string): { status: number | null; output: string } {
  const r = spawnSync(process.execPath, [TYPEDOC_BIN, '--options', configPath], {
    cwd: dirname(configPath),
    encoding: 'utf8',
    timeout: 60_000,
  });
  return { status: r.status, output: `${r.stdout ?? ''}${r.stderr ?? ''}` };
}

function fixtureSource(linkTarget: string): string {
  return [
    `/** Points to {@link ${linkTarget}}. */`,
    'export class Holder {',
    '  /** Runs. */',
    '  run(): void {}',
    '}',
    '',
    '/** Link target. */',
    'export class Target {}',
  ].join('\n');
}

describe('typedoc.json 校验配置', () => {
  it('validation 警告（坏链接）升级为 error', () => {
    expect(repoCfg.treatValidationWarningsAsErrors).toBe(true);
  });
  it('普通警告保持 warn 不拦（treatWarningsAsErrors 不为 true）', () => {
    expect(repoCfg.treatWarningsAsErrors).not.toBe(true);
  });
  it('validation.invalidLink 未被显式关闭（默认即开）', () => {
    expect(repoCfg.validation?.invalidLink ?? true).toBe(true);
  });
});

describe('坏链接 → 退出码非 0（最小 fixture）', () => {
  it('好链接对照：退出码 0 且无链接解析失败', () => {
    withFixture(fixtureSource('Target'), (configPath) => {
      const { status, output } = runTypedoc(configPath);
      expect(output).not.toContain('Failed to resolve link');
      expect(status).toBe(0);
    });
  });
  it('坏链接 {@link NoSuchSymbol}：退出码非 0 且报解析失败', () => {
    withFixture(fixtureSource('NoSuchSymbol'), (configPath) => {
      const { status, output } = runTypedoc(configPath);
      expect(output).toContain('Failed to resolve link to "NoSuchSymbol"');
      expect(status).not.toBe(0);
    });
  });
});
