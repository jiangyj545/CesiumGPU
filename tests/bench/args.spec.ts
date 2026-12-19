import { describe, expect, it } from 'vitest';
import { parseArgs, UsageError, HELP_TEXT } from '../../scripts/bench/lib/args.mjs';

describe('bench/lib/args', () => {
  it('缺省值：不运行/不检查/不写基线，全部可选项关闭', () => {
    expect(parseArgs([])).toEqual({
      scene: null, list: false, json: false, out: null, repeat: null, warmup: null, frames: null,
      compare: null, check: false, writeBaseline: false, force: false, requireBaseline: false,
      updateFixtures: false, keep: false, help: false,
    });
  });

  it('--scene / --only 合并去重并拆分逗号', () => {
    const o = parseArgs(['--scene', 'a, b', '--only=c', '--scene', 'a']);
    expect(o.scene).toEqual(['a', 'b', 'c']);
  });

  it('--flag=value 与 --flag value 等价', () => {
    expect(parseArgs(['--repeat=3']).repeat).toBe(3);
    expect(parseArgs(['--repeat', '3']).repeat).toBe(3);
    expect(parseArgs(['--out', 'x/y']).out).toBe('x/y');
    expect(parseArgs(['--compare', 'prev/result.json']).compare).toBe('prev/result.json');
    expect(parseArgs(['--compare=prev/result.json']).compare).toBe('prev/result.json');
    expect(parseArgs(['--compare', '  prev/r.json  ']).compare).toBe('prev/r.json');
  });

  it('布尔开关', () => {
    const o = parseArgs(['--list', '--json', '--check', '--write-baseline', '--force',
      '--require-baseline', '--update-fixtures', '--keep']);
    expect(o).toMatchObject({
      list: true, json: true, check: true, writeBaseline: true, force: true,
      requireBaseline: true, updateFixtures: true, keep: true,
    });
    expect(parseArgs(['-h']).help).toBe(true);
    expect(parseArgs(['--help']).help).toBe(true);
  });

  it('非法数字被拒（repeat >= 1 / warmup >= 0 / frames >= 1 / 只收非负整数）', () => {
    expect(() => parseArgs(['--repeat', '0'])).toThrow(UsageError);
    expect(() => parseArgs(['--repeat', '1.5'])).toThrow(UsageError);
    expect(() => parseArgs(['--repeat', 'abc'])).toThrow(UsageError);
    expect(() => parseArgs(['--warmup', '-1'])).toThrow(UsageError);
    expect(() => parseArgs(['--frames', '0'])).toThrow(UsageError);
    expect(parseArgs(['--warmup', '0']).warmup).toBe(0);
    expect(parseArgs(['--frames', '1']).frames).toBe(1);
  });

  it('未知参数 / 缺值 / 空场景名 / 多余位置参数 / 布尔带值 → UsageError', () => {
    expect(() => parseArgs(['--bogus'])).toThrow(UsageError);
    expect(() => parseArgs(['--scene'])).toThrow(UsageError);
    expect(() => parseArgs(['--scene', ' , '])).toThrow(UsageError);
    expect(() => parseArgs(['--out', ''])).toThrow(UsageError);
    expect(() => parseArgs(['positional'])).toThrow(UsageError);
    expect(() => parseArgs(['--json=false'])).toThrow(UsageError);
    expect(() => parseArgs(['--out'])).toThrow(UsageError);
    expect(() => parseArgs(['--compare'])).toThrow(UsageError);
    expect(() => parseArgs(['--compare', '   '])).toThrow(UsageError);
    expect(() => parseArgs(['--compare='])).toThrow(UsageError);
  });

  it('帮助文本包含用法与退出码口径', () => {
    expect(HELP_TEXT).toContain('--check');
    expect(HELP_TEXT).toContain('--write-baseline');
    expect(HELP_TEXT).toContain('--compare');
    expect(HELP_TEXT).toContain('退出码');
  });
});
