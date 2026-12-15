/**
 * workerUrl.ts —— 库产物 Worker 资源 URL 解析（纯函数 + 运行环境探测）。
 *
 * 背景：库被部署到子路径（如 https://host/maps/app/）时，Worker 资源地址不能是
 * 站点根绝对路径 `/assets/...`；必须以「库文件所在目录」为基准解析。
 *
 * 解析优先级：
 *   1. 显式覆盖（override 参数 / configureSensorWorkerUrl 设置的值），原样返回；
 *   2. 经典脚本（UMD）：模块加载瞬间捕获的 document.currentScript.src；
 *   3. ESM 产物：import.meta.url；
 *   4. 兜底：location.href；
 *   5. 无任何可用基准（如 Node 裸 vm）：原样返回 assetUrl。
 *
 * 产物形态实测（Vite 5.4.21 + base:'./' + renderBuiltUrl 返回相对字面量）：
 *   - ESM：资源 URL 是相对字面量 './assets/sensorEncode.worker-*.js'，基准为 import.meta.url；
 *   - UMD：Rollup 把源码里的 import.meta.url 替换为
 *     `typeof document>"u"&&typeof location>"u" ? require("url").pathToFileURL(__filename).href
 *      : typeof document>"u" ? location.href
 *      : document.currentScript&&...&&document.currentScript.src
 *        || new URL("cesiumgpu.umd.js", document.baseURI).href`。
 *     currentScript 在脚本执行完后变为 null、且空沙箱（无 require）求值会抛错，
 *     所以这里在模块加载时自行捕获 currentScript.src，import.meta.url 只在惰性路径上读取。
 */

/** 解析 Worker 资源 URL 时可注入的运行环境（单测用于覆盖各分支）。 */
export interface WorkerUrlEnvironment {
  /** ESM 模块自身 URL（import.meta.url）；经典脚本环境下为 null。 */
  moduleUrl?: string | null;
  /** 经典脚本（UMD）加载瞬间捕获的 document.currentScript.src。 */
  scriptUrl?: string | null;
  /** 无脚本来源时的最后回退（location.href）。 */
  locationHref?: string | null;
}

/** 模块加载瞬间捕获 classic script 的 src（脚本执行结束后 currentScript 会变成 null）。 */
const capturedScriptUrl: string | null = (() => {
  if (typeof document === 'undefined') return null;
  const current = document.currentScript;
  if (!current || !('src' in current) || typeof current.src !== 'string') return null;
  const src = current.src.trim();
  return src.length > 0 ? src : null;
})();

let configuredWorkerUrl: string | null = null;

/**
 * 公开覆盖入口：显式指定 SensorCam 编码 Worker 地址（null 或空串恢复默认相对解析）。
 *
 * 生效时机：必须在首次采集之前调用——Worker 池在首次 encode()/warmup()/usesWorkers()
 * 时一次性创建全部 Worker 并读取当时的覆盖值；已创建的池不受后续配置影响，
 * 之后再调用只对新建的 SensorCam 实例生效。
 */
export function configureSensorWorkerUrl(workerUrl: string | null): void {
  if (workerUrl !== null && typeof workerUrl !== 'string') {
    throw new TypeError('configureSensorWorkerUrl: workerUrl 必须是字符串或 null');
  }
  const trimmed = workerUrl === null ? '' : workerUrl.trim();
  configuredWorkerUrl = trimmed.length > 0 ? trimmed : null;
}

/** 读取 configureSensorWorkerUrl 设置的覆盖值（未设置返回 null）。 */
export function getSensorWorkerUrlOverride(): string | null {
  return configuredWorkerUrl;
}

function readImportMetaUrl(): string | null {
  try {
    const url: unknown = import.meta.url;
    return typeof url === 'string' && url.length > 0 ? url : null;
  } catch {
    // 非 ESM 环境（如 UMD 空沙箱）Rollup 替换出的表达式可能不可求值（require 未定义）：
    // 视为该环境没有模块 URL 基准，交给 scriptUrl / locationHref 兜底。
    return null;
  }
}

function defaultWorkerUrlEnvironment(): WorkerUrlEnvironment {
  return {
    moduleUrl: readImportMetaUrl(),
    scriptUrl: capturedScriptUrl,
    locationHref: typeof location !== 'undefined' && typeof location.href === 'string'
      ? location.href
      : null,
  };
}

function firstNonEmpty(values: Array<string | null | undefined>): string | null {
  for (const value of values) {
    if (typeof value === 'string') {
      const trimmed = value.trim();
      if (trimmed.length > 0) return trimmed;
    }
  }
  return null;
}

/**
 * 解析 Worker 资源地址：override 优先；否则以库文件所在目录为基准解析相对 assetUrl。
 * @param assetUrl 打包产物里的资源地址（通常为 './assets/sensorEncode.worker-*.js'）
 * @param override 显式覆盖地址（原样使用；null/空串视为未覆盖；undefined 时回退 configureSensorWorkerUrl 设置的值）
 * @param environment 运行环境（缺省自动探测；单测可注入）
 */
export function resolveWorkerUrl(
  assetUrl: string,
  override?: string | null,
  environment?: WorkerUrlEnvironment,
): string {
  if (typeof assetUrl !== 'string' || assetUrl.length === 0) {
    throw new TypeError('resolveWorkerUrl: assetUrl 必须是非空字符串');
  }
  if (override !== undefined && override !== null && typeof override !== 'string') {
    throw new TypeError('resolveWorkerUrl: override 必须是字符串、null 或 undefined');
  }
  const overrideSource = override === undefined ? configuredWorkerUrl : override;
  const explicit = typeof overrideSource === 'string' ? overrideSource.trim() : '';
  if (explicit.length > 0) return explicit;

  const env = environment ?? defaultWorkerUrlEnvironment();
  const base = firstNonEmpty([env.scriptUrl, env.moduleUrl, env.locationHref]);
  if (base === null) return assetUrl;
  return new URL(assetUrl, base).href;
}
