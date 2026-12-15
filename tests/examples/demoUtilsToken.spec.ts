// demo-utils.js 天地图 token 运行时解析单测：优先级、空白/异常来源、无 token 回退 gaode-sat + 提示文案。
import { describe, expect, it, vi } from 'vitest';
// @ts-ignore -- 本仓 devDependencies 不含 @types/node（tsconfig 的 types 只有 @webgpu/types）：
// node:fs / node:path / __dirname 由 vitest 的 node 环境在运行时提供，这里只放过类型解析。
import { readFileSync } from 'node:fs';
// @ts-ignore -- 同上
import { join } from 'node:path';

declare const __dirname: string;

interface TokenResult {
  token: string;
  source: 'url' | 'config' | 'localStorage';
}

interface PresetChoice {
  presetName: string;
  preset: { url: string; detectPlaceholderTile?: boolean; [k: string]: unknown };
  token: string | null;
  tokenSource: string | null;
  notice: string | null;
}

interface DemoUtilsLike {
  resolveTiandituToken(env?: {
    search?: string;
    config?: { tiandituToken?: unknown } | null;
    storage?: { getItem(k: string): unknown } | null;
  }): TokenResult | null;
  resolveImageryPreset(
    imagery?: string,
    env?: {
      search?: string;
      config?: { tiandituToken?: unknown } | null;
      storage?: { getItem(k: string): unknown } | null;
    }
  ): PresetChoice;
  IMAGERY_PRESETS: Record<string, { url: string; detectPlaceholderTile?: boolean }>;
  TOKEN_MISSING_NOTICE: string;
}

const ROOT = join(__dirname, '../..');
const DEMO_UTILS_PATH = join(ROOT, 'public/examples/js/demo-utils.js');
const DEMO_CONFIG_EXAMPLE_PATH = join(ROOT, 'public/examples/js/demo-config.example.js');
const DEMO_UTILS_SRC = readFileSync(DEMO_UTILS_PATH, 'utf8');

/** 把 demo-utils.js 普通脚本求值到一个假 window 上（文档缺失时其配置加载自守卫跳过）。 */
function loadDemoUtils(): DemoUtilsLike {
  const fakeWindow: { DemoUtils?: DemoUtilsLike } = {};
  new Function('window', DEMO_UTILS_SRC)(fakeWindow);
  if (!fakeWindow.DemoUtils) throw new Error('demo-utils.js 没有挂载 window.DemoUtils');
  return fakeWindow.DemoUtils;
}

const DU = loadDemoUtils();
const EMPTY_ENV = { search: '', config: null, storage: null };

describe('demo-utils.js 天地图 token 运行时解析', () => {
  it('优先级：URL 参数 ?tdtToken= 高于 config，config 高于 localStorage', () => {
    // 1) URL 参数最高
    expect(DU.resolveTiandituToken({
      search: '?bench=1&tdtToken=url-token',
      config: { tiandituToken: 'cfg-token' },
      storage: { getItem: () => 'ls-token' },
    })).toEqual({ token: 'url-token', source: 'url' });

    // 2) 无 URL 参数 → config
    expect(DU.resolveTiandituToken({
      search: '?bench=1',
      config: { tiandituToken: 'cfg-token' },
      storage: { getItem: () => 'ls-token' },
    })).toEqual({ token: 'cfg-token', source: 'config' });

    // 3) 无 URL 参数、无 config → localStorage
    expect(DU.resolveTiandituToken({
      search: '',
      config: null,
      storage: { getItem: (k: string) => (k === 'cesiumgpu.tdtToken' ? 'ls-token' : null) },
    })).toEqual({ token: 'ls-token', source: 'localStorage' });
  });

  it('token 来源的空串/空白/非字符串被跳过，URL 编码会还原、写入 url 时会转义', () => {
    expect(DU.resolveTiandituToken({
      search: '?tdtToken=%20%20',
      config: { tiandituToken: '  ' },
      storage: { getItem: () => '' },
    })).toBeNull();
    expect(DU.resolveTiandituToken({
      search: '',
      config: { tiandituToken: 12345 },
      storage: null,
    })).toBeNull();
    expect(DU.resolveTiandituToken({ search: '?tdtToken=a%2Bb', config: null, storage: null }))
      .toEqual({ token: 'a+b', source: 'url' });

    const choice = DU.resolveImageryPreset(undefined, {
      search: '?tdtToken=a%20b%26c',
      config: null,
      storage: null,
    });
    expect(choice.presetName).toBe('tianditu');
    expect(choice.preset.url).toContain('tk=a%20b%26c');
    expect(choice.preset.url).not.toContain('{tdtToken}');
  });

  it('localStorage 读取抛错时不崩溃：告警一次并继续回退', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const env = {
        search: '',
        config: null,
        storage: { getItem: () => { throw new Error('SecurityError'); } },
      };
      expect(DU.resolveTiandituToken(env)).toBeNull();
      expect(warn).toHaveBeenCalledTimes(1);
    } finally {
      warn.mockRestore();
    }
  });

  it('访问 window.localStorage 属性本身抛 SecurityError 时不崩溃：告警并回退 gaode-sat', () => {
    // Chrome/Safari「阻止所有 Cookie」或沙箱 iframe 下，访问 window.localStorage
    // 属性本身即抛（不必到 getItem）；断言不抛、返回回退预设。
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const throwingWindow: { DemoUtils?: DemoUtilsLike } = {};
      Object.defineProperty(throwingWindow, 'localStorage', {
        configurable: true,
        get() { throw new Error('SecurityError'); },
      });
      new Function('window', DEMO_UTILS_SRC)(throwingWindow);
      const du = throwingWindow.DemoUtils;
      if (!du) throw new Error('demo-utils.js 没有挂载 window.DemoUtils');
      // storage 未注入 → 走 global.localStorage 属性读取 → getter 抛错被捕获
      expect(du.resolveTiandituToken({ search: '', config: null })).toBeNull();
      expect(warn).toHaveBeenCalled();
      const choice = du.resolveImageryPreset(undefined, { search: '', config: null });
      expect(choice.presetName).toBe('gaode-sat');
      expect(choice.notice).toBe(du.TOKEN_MISSING_NOTICE);
    } finally {
      warn.mockRestore();
    }
  });

  it('三种来源全无 → resolveImageryPreset 返回回退预设 gaode-sat 并带提示文案', () => {
    expect(DU.resolveTiandituToken(EMPTY_ENV)).toBeNull();
    const choice = DU.resolveImageryPreset(undefined, EMPTY_ENV);
    expect(choice.presetName).toBe('gaode-sat');
    expect(choice.token).toBeNull();
    expect(choice.tokenSource).toBeNull();
    expect(choice.preset.url).toBe(DU.IMAGERY_PRESETS['gaode-sat'].url);
    expect(choice.notice).toBe(DU.TOKEN_MISSING_NOTICE);
    expect(choice.notice).toContain('未配置天地图 token');
    expect(choice.notice).toContain('高德卫星');
    expect(choice.notice).toContain('docs/guides/quick-start.md');
  });

  it('有 token 时 tianditu 预设 url 写入 tk 且保留 detectPlaceholderTile 开关', () => {
    const choice = DU.resolveImageryPreset('tianditu', {
      search: '',
      config: { tiandituToken: 'tok123' },
      storage: null,
    });
    expect(choice.presetName).toBe('tianditu');
    expect(choice.token).toBe('tok123');
    expect(choice.tokenSource).toBe('config');
    expect(choice.notice).toBeNull();
    expect(choice.preset.url).toContain('&tk=tok123');
    expect(choice.preset.url).not.toContain('{tdtToken}');
    expect(choice.preset.detectPlaceholderTile).toBe(true);
  });

  it('显式高德/OSM 预设不需要 token；未知预设名沿用回退 tianditu 的旧语义', () => {
    for (const name of ['gaode-sat', 'gaode-vec', 'osm']) {
      const choice = DU.resolveImageryPreset(name, EMPTY_ENV);
      expect(choice.presetName).toBe(name);
      expect(choice.notice).toBeNull();
    }
    const unknownNoToken = DU.resolveImageryPreset('nope', EMPTY_ENV);
    expect(unknownNoToken.presetName).toBe('gaode-sat');
    expect(unknownNoToken.notice).toBe(DU.TOKEN_MISSING_NOTICE);
    const unknownWithToken = DU.resolveImageryPreset('nope', {
      search: '?tdtToken=u',
      config: null,
      storage: null,
    });
    expect(unknownWithToken.presetName).toBe('tianditu');
    expect(unknownWithToken.preset.url).toContain('&tk=u');
  });

  it('源码里不再有写死的 tk：预设只保留 {tdtToken} 占位符，模板 token 留空', () => {
    expect(DU.IMAGERY_PRESETS.tianditu.url).toContain('tk={tdtToken}');
    expect(DEMO_UTILS_SRC).not.toMatch(/tk=[0-9a-f]{32}/i);
    const fakeWindow: { CESIUMGPU_DEMO_CONFIG?: { tiandituToken?: unknown } } = {};
    new Function('window', readFileSync(DEMO_CONFIG_EXAMPLE_PATH, 'utf8'))(fakeWindow);
    expect(fakeWindow.CESIUMGPU_DEMO_CONFIG).toBeDefined();
    expect(fakeWindow.CESIUMGPU_DEMO_CONFIG?.tiandituToken).toBe('');
  });
});
