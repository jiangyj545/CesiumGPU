import { describe, expect, it } from 'vitest';
import {
  DEFAULT_VIEWPORT, FIXTURES_DIR, PAGES_DIR, benchChromeArgs, findFreePortAvoidingUnsafe,
  isChromeUnsafePort, mimeTypeFor, nextSafePort, shouldRemoveWorkDir,
} from '../../scripts/bench/lib/session.mjs';

/**
 * session.mjs 的纯函数部分：Chrome 受限端口排除（冒烟暴露：vite 端口抽到 6000 → Chrome 拒连 → 导航落空）、
 * 静态托管 MIME、固定视口常量。不启动 vite / 浏览器（withBenchSession 本体由真机冒烟覆盖）。
 */
describe('bench/lib/session：Chrome 受限端口', () => {
  it('isChromeUnsafePort：6000 / 6665–6669 / 6697 / 10080 / 5060 / 6566 / 22 等受限；常见端口放行；非法端口视为不安全', () => {
    for (const p of [6000, 6665, 6666, 6667, 6668, 6669, 6697, 10080, 5060, 5061, 6566, 22, 21, 1719]) {
      expect(isChromeUnsafePort(p)).toBe(true);
    }
    for (const p of [5600, 6001, 6670, 10081, 8080, 9900, 1280, 3000, 65535]) {
      expect(isChromeUnsafePort(p)).toBe(false);
    }
    for (const p of [0, -1, 70000, 1.5, Number.NaN, 80.5]) {
      expect(isChromeUnsafePort(p)).toBe(true);
    }
    expect(isChromeUnsafePort('80' as unknown as number)).toBe(true);
  });

  it('nextSafePort：返回 >= start 的第一个 Chrome 允许端口', () => {
    expect(nextSafePort(5600)).toBe(5600);
    expect(nextSafePort(6000)).toBe(6001);
    expect(nextSafePort(6665)).toBe(6670);
    expect(nextSafePort(10080)).toBe(10081);
    expect(nextSafePort(5060)).toBe(5062);
  });

  it('findFreePortAvoidingUnsafe：起始落在受限端口（6000）也会跳过并返回可 bind 的安全端口', async () => {
    const port = await findFreePortAvoidingUnsafe(6000, 10);
    expect(Number.isInteger(port)).toBe(true);
    expect(port).toBeGreaterThanOrEqual(6001);
    expect(port).toBeLessThan(6100);
    expect(isChromeUnsafePort(port)).toBe(false);
    expect(port).not.toBe(6000);
    const debugLike = await findFreePortAvoidingUnsafe(9900, 300);
    expect(isChromeUnsafePort(debugLike)).toBe(false);
    expect(debugLike).toBeGreaterThanOrEqual(9900);
    expect(debugLike).toBeLessThan(9900 + 300);
  });

  it('findFreePortAvoidingUnsafe：整段都是受限端口时放宽到之后的安全候选', async () => {
    // 6665–6669 共 5 个受限端口：span=1 内没有候选 → 回退循环从 6670 起找
    const port = await findFreePortAvoidingUnsafe(6665, 1);
    expect(isChromeUnsafePort(port)).toBe(false);
    expect(port).toBeGreaterThanOrEqual(6670);
  });
});

describe('bench/lib/session：托管常量', () => {
  it('mimeTypeFor：json/gltf/glb/b3dm/pnts/ply/html/wgsl', () => {
    expect(mimeTypeFor('tileset.json')).toContain('application/json');
    expect(mimeTypeFor('a.gltf')).toBe('model/gltf+json');
    expect(mimeTypeFor('a.glb')).toBe('model/gltf-binary');
    expect(mimeTypeFor('0.b3dm')).toBe('application/octet-stream');
    expect(mimeTypeFor('0.pnts')).toBe('application/octet-stream');
    expect(mimeTypeFor('s.ply')).toBe('application/octet-stream');
    expect(mimeTypeFor('p.html')).toContain('text/html');
    expect(mimeTypeFor('s.wgsl')).toContain('text/plain');
    expect(mimeTypeFor('noext')).toBe('application/octet-stream');
  });

  it('固定视口 1280×720；夹具 / 页面目录在仓库内的约定位置', () => {
    expect(DEFAULT_VIEWPORT).toEqual({ width: 1280, height: 720 });
    expect(FIXTURES_DIR.replace(/\\/g, '/')).toMatch(/\/\.omc\/tmp\/bench\/fixtures$/);
    expect(PAGES_DIR.replace(/\\/g, '/')).toMatch(/\/scripts\/bench\/pages$/);
  });
});

describe('bench/lib/session：Chrome 参数与工作目录保留', () => {
  it('benchChromeArgs：webgpu/无头/独占 profile/dpr 1/1280×720 视口 + H1 帧率·VSync·后台节流开关', () => {
    const args = benchChromeArgs({ port: 9333, profileDir: '/tmp/p', viewport: { width: 1280, height: 720 } });
    expect(args).toContain('--headless=new');
    expect(args).toContain('--enable-unsafe-webgpu');
    expect(args).toContain('--no-sandbox');
    expect(args).toContain('--disable-gpu-sandbox');
    expect(args).toContain('--remote-debugging-port=9333');
    expect(args).toContain('--user-data-dir=/tmp/p');
    expect(args).toContain('--force-device-scale-factor=1');
    expect(args).toContain('--window-size=1280,720');
    expect(args).toContain('--disable-frame-rate-limit');
    expect(args).toContain('--disable-gpu-vsync');
    expect(args).toContain('--disable-background-timer-throttling');
    expect(args).toContain('--disable-renderer-backgrounding');
    expect(args).toContain('--disable-backgrounding-occluded-windows');
    expect(args[args.length - 1]).toBe('about:blank');
    // 缺省视口回退 1280×720
    expect(benchChromeArgs({ port: 1, profileDir: '/p' })).toContain('--window-size=1280,720');
  });

  it('shouldRemoveWorkDir：仅「无错 + 清理净 + 未 --keep」删；失败/不净/--keep 保留', () => {
    expect(shouldRemoveWorkDir({ error: null, cleanupClean: true, keep: false })).toBe(true);
    expect(shouldRemoveWorkDir({ error: null, cleanupClean: true, keep: true })).toBe(false);
    expect(shouldRemoveWorkDir({ error: new Error('x'), cleanupClean: true, keep: false })).toBe(false);
    expect(shouldRemoveWorkDir({ error: null, cleanupClean: false, keep: false })).toBe(false);
    expect(shouldRemoveWorkDir({})).toBe(false);
  });
});
