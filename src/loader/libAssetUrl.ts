/**
 * libAssetUrl.ts —— 库产物静态资产（WASM 等）的相对 URL 解析（纯函数 + 环境探测）。
 *
 * 背景：`src/loader` 不能依赖 `src/sensors`（`scripts/import-boundaries.json` 的
 * loader.only 白名单没有 sensors），因此这里复刻 `src/sensors/workerUrl.ts` 的解析思路：
 * 库产物（`vite.lib.config.ts`）经 `renderBuiltUrl` 把 `?url` 资产写成相对字面量
 * `./assets/<name>.wasm`，运行时必须以「库文件所在目录」为基准解析，而不是站点根。
 *
 * 解析优先级：
 *   1. 显式覆盖（override 参数 / `configureDracoDecoder({ wasmUrl })`），原样返回；
 *   2. 经典脚本（UMD）：模块加载瞬间捕获的 `document.currentScript.src`；
 *   3. ESM 产物：`import.meta.url`；
 *   4. 兜底：`location.href`；
 *   5. 无任何可用基准（如 Node 裸 vm / 纯 Node 脚本）：原样返回 assetUrl。
 *
 * UMD 产物里 `import.meta.url` 会被 Rollup 替换成含 `require("url")` / `__filename`
 * 的表达式，空沙箱求值可能抛错——所以 `import.meta.url` 只在惰性路径上读取，并包 try/catch；
 * classic script 的 src 在脚本执行结束后 `document.currentScript` 会变 null，故在模块加载
 * 瞬间捕获。
 */

/** 解析库资产 URL 时可注入的运行环境（单测 / 自检用于覆盖各分支）。 */
export interface LibAssetUrlEnvironment {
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

function defaultLibAssetEnvironment(): LibAssetUrlEnvironment {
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
 * 解析库产物静态资产 URL：override 优先；否则以库文件所在目录为基准解析相对 assetUrl。
 *
 * @param assetUrl 打包产物里的资源地址（通常为 './assets/draco_decoder_gltf-*.wasm'）
 * @param override 显式覆盖地址（原样使用；null/空串视为未覆盖；undefined 时按默认解析）
 * @param environment 运行环境（缺省自动探测；自检可注入）
 */
export function resolveLibAssetUrl(
  assetUrl: string,
  override?: string | null,
  environment?: LibAssetUrlEnvironment,
): string {
  if (typeof assetUrl !== 'string' || assetUrl.length === 0) {
    throw new TypeError('resolveLibAssetUrl: assetUrl 必须是非空字符串');
  }
  if (override !== undefined && override !== null && typeof override !== 'string') {
    throw new TypeError('resolveLibAssetUrl: override 必须是字符串、null 或 undefined');
  }
  const explicit = typeof override === 'string' ? override.trim() : '';
  if (explicit.length > 0) return explicit;

  const env = environment ?? defaultLibAssetEnvironment();
  const base = firstNonEmpty([env.scriptUrl, env.moduleUrl, env.locationHref]);
  if (base === null) return assetUrl;
  return new URL(assetUrl, base).href;
}
