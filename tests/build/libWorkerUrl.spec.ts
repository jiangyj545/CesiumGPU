/**
 * libWorkerUrl.spec.ts —— 库产物 Worker URL 子路径部署安全（P-A2）回归。
 *
 * ① resolveWorkerUrl 纯函数各分支（注入环境精确断言 + 缺省环境探测）；
 * ② configureSensorWorkerUrl 覆盖入口（设置 / 清空 / 非法输入显式抛错）；
 * ③ findRootAbsoluteWorkerUrls 检测函数（含反例假产物必检出）；
 * ④ dist-lib 两份产物若已构建：断言 ESM/UMD 无根绝对 worker URL 且含相对 worker 地址；
 *    未构建时跳过（用例名注明「未构建时以纯函数 + 反例为准」）。
 */
import { afterEach, describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  configureSensorWorkerUrl,
  getSensorWorkerUrlOverride,
  resolveWorkerUrl,
} from '../../src/sensors/workerUrl';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const ESM_PATH = resolve(REPO, 'dist-lib', 'cesiumgpu.es.mjs');
const UMD_PATH = resolve(REPO, 'dist-lib', 'cesiumgpu.umd.js');

/**
 * 找出文本里所有根绝对 worker URL 字符串（形如 "/assets/...worker...js"，含可选 query）。
 * 引号定界、不允许空白；相对（'./...'）与完整外链（https://...）天然不匹配。
 */
function findRootAbsoluteWorkerUrls(code: string): string[] {
  const re = /(["'`])(\/[^"'`\s]*worker[^"'`\s]*\.js(?:\?[^"'`\s]*)?)\1/g;
  const hits = new Set<string>();
  let m: RegExpExecArray | null;
  while ((m = re.exec(code)) !== null) hits.add(m[2]);
  return [...hits];
}

describe('resolveWorkerUrl 纯函数分支', () => {
  afterEach(() => configureSensorWorkerUrl(null));

  const REL = './assets/sensorEncode.worker-AbCd1234.js';
  const ABS_DEV = '/src/sensors/sensorEncode.worker.ts?worker_file&type=module';

  it('override 优先于一切环境基准', () => {
    const env = {
      scriptUrl: 'https://host/maps/app/cesiumgpu.umd.js',
      moduleUrl: null,
      locationHref: null,
    };
    expect(resolveWorkerUrl(REL, 'https://cdn.example/w/worker.js', env)).toBe('https://cdn.example/w/worker.js');
    expect(resolveWorkerUrl(REL, null, env)).toBe('https://host/maps/app/assets/sensorEncode.worker-AbCd1234.js');
  });

  it('ESM：以 import.meta.url 所在目录为基准解析相对地址', () => {
    const env = { moduleUrl: 'https://host/maps/app/cesiumgpu.es.mjs' };
    expect(resolveWorkerUrl(REL, null, env)).toBe('https://host/maps/app/assets/sensorEncode.worker-AbCd1234.js');
  });

  it('经典脚本（UMD）：以加载时捕获的 currentScript.src 为基准', () => {
    const env = {
      scriptUrl: 'https://host/maps/app/cesiumgpu.umd.js?v=3',
      moduleUrl: null,
      locationHref: 'https://host/maps/app/pages/index.html',
    };
    expect(resolveWorkerUrl(REL, null, env)).toBe('https://host/maps/app/assets/sensorEncode.worker-AbCd1234.js');
  });

  it('currentScript 拿不到时回退 location.href', () => {
    const env = { moduleUrl: null, locationHref: 'https://host/maps/app/index.html' };
    expect(resolveWorkerUrl(REL, null, env)).toBe('https://host/maps/app/assets/sensorEncode.worker-AbCd1234.js');
  });

  it('无任何基准（如 Node 裸 vm）时原样返回 assetUrl', () => {
    expect(resolveWorkerUrl(REL, null, {})).toBe(REL);
    expect(resolveWorkerUrl(ABS_DEV, null, {})).toBe(ABS_DEV);
  });

  it('dev / 应用构建的根绝对 assetUrl 也能按基准解析', () => {
    const env = { moduleUrl: 'http://localhost:5173/src/sensors/sensorWorkerPool.ts' };
    expect(resolveWorkerUrl(ABS_DEV, null, env)).toBe('http://localhost:5173/src/sensors/sensorEncode.worker.ts?worker_file&type=module');
  });

  it('缺省环境探测：ESM 下按 import.meta.url 解析出绝对 URL', () => {
    const resolved = resolveWorkerUrl(REL);
    expect(resolved).not.toBe(REL);
    expect(resolved.endsWith('/assets/sensorEncode.worker-AbCd1234.js')).toBe(true);
  });

  it('非法输入显式抛错（不静默降级）', () => {
    expect(() => resolveWorkerUrl('')).toThrow(TypeError);
    expect(() => resolveWorkerUrl(REL, 123 as unknown as string)).toThrow(TypeError);
  });
});

describe('configureSensorWorkerUrl 覆盖入口', () => {
  afterEach(() => configureSensorWorkerUrl(null));

  it('设置后 getSensorWorkerUrlOverride 返回该值，resolveWorkerUrl 缺省 override 时也生效', () => {
    configureSensorWorkerUrl('https://cdn.example/sensorEncode.worker.js');
    expect(getSensorWorkerUrlOverride()).toBe('https://cdn.example/sensorEncode.worker.js');
    const rel = './assets/sensorEncode.worker-AbCd1234.js';
    expect(resolveWorkerUrl(rel, getSensorWorkerUrlOverride())).toBe('https://cdn.example/sensorEncode.worker.js');
    expect(resolveWorkerUrl(rel)).toBe('https://cdn.example/sensorEncode.worker.js');
    const env = { moduleUrl: 'https://host/maps/app/cesiumgpu.es.mjs' };
    expect(resolveWorkerUrl(rel, null, env)).toBe('https://host/maps/app/assets/sensorEncode.worker-AbCd1234.js');
  });

  it('null / 空白串清空覆盖', () => {
    configureSensorWorkerUrl('https://cdn.example/w.js');
    configureSensorWorkerUrl(null);
    expect(getSensorWorkerUrlOverride()).toBeNull();
    configureSensorWorkerUrl('https://cdn.example/w.js');
    configureSensorWorkerUrl('   ');
    expect(getSensorWorkerUrlOverride()).toBeNull();
  });

  it('非字符串显式抛错', () => {
    expect(() => configureSensorWorkerUrl(123 as unknown as string)).toThrow(TypeError);
  });
});

describe('findRootAbsoluteWorkerUrls 反例检测', () => {
  it('识别根绝对形态，不误报相对 / 外链 / 裸相对', () => {
    expect(findRootAbsoluteWorkerUrls('new URL("/assets/sensorEncode.worker-1a2b3c4d.js", u)'))
      .toEqual(['/assets/sensorEncode.worker-1a2b3c4d.js']);
    expect(findRootAbsoluteWorkerUrls('new URL("./assets/sensorEncode.worker-1a2b3c4d.js", u)')).toEqual([]);
    expect(findRootAbsoluteWorkerUrls('"https://cdn.example/worker.js"')).toEqual([]);
    expect(findRootAbsoluteWorkerUrls('"assets/sensorEncode.worker-1a2b3c4d.js"')).toEqual([]);
  });

  it('去重并支持可选 query', () => {
    const code = 'a="/assets/a.worker.js?v=2";b="/assets/a.worker.js?v=2";c="/assets/b.worker.js"';
    expect(findRootAbsoluteWorkerUrls(code)).toEqual(['/assets/a.worker.js?v=2', '/assets/b.worker.js']);
  });
});

describe('dist-lib 产物（未构建时以纯函数 + 反例为准）', () => {
  const built = existsSync(ESM_PATH) && existsSync(UMD_PATH);

  it.skipIf(!built)('ESM 产物无根绝对 worker URL 且含相对 worker 地址', () => {
    const code = readFileSync(ESM_PATH, 'utf8');
    expect(findRootAbsoluteWorkerUrls(code)).toEqual([]);
    expect(code).toContain('./assets/sensorEncode.worker-');
  });

  it.skipIf(!built)('UMD 产物无根绝对 worker URL 且含相对 worker 地址', () => {
    const code = readFileSync(UMD_PATH, 'utf8');
    expect(findRootAbsoluteWorkerUrls(code)).toEqual([]);
    expect(code).toContain('./assets/sensorEncode.worker-');
  });
});
