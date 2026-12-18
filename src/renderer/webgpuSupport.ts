/**
 * WebGPU capability detection and typed initialization errors.
 *
 * 纯逻辑模块（零引擎依赖）：
 * - `detectWebGPUSupport` 不读全局，navigator 形状由调用方注入，node 可直测；
 * - `WebGPUInitError` 给初始化失败的每个分支一个稳定的 `code`，调用方不必解析英文消息串。
 */

/** 同步能力检测结果的原因（`supported` = 浏览器暴露 `navigator.gpu`）。 */
export type WebGPUSupportReason = 'supported' | 'no-navigator-gpu' | 'insecure-context';

/**
 * {@link detectWebGPUSupport} 的返回值：可判别联合（按 `supported` 窄化）。
 * - `supported: true` → `reason` 恒为 `'supported'`；
 * - `supported: false` → `reason` 为 `'no-navigator-gpu'` 或 `'insecure-context'`（可直接作 `WebGPUInitError` 的 `code`）。
 */
export type WebGPUSupportInfo =
  | {
      /** 浏览器暴露了 `navigator.gpu`（仅同步可判；能否拿到适配器要等异步 `initialize`）。 */
      supported: true;
      /** 判定结果恒为 `supported`。 */
      reason: 'supported';
    }
  | {
      /** 浏览器未暴露 `navigator.gpu`（或不存在 navigator）。 */
      supported: false;
      /** 不支持的原因：`no-navigator-gpu` / `insecure-context`。 */
      reason: 'no-navigator-gpu' | 'insecure-context';
    };

/**
 * 同步检测 WebGPU 能力（不读全局，navigator 形状由调用方注入）。
 *
 * 有 `gpu` 即判支持（优先于 `isSecureContext`，因为浏览器在非安全上下文里通常已不暴露 `gpu`）；
 * 无 `gpu` 且 `isSecureContext === false` 特化为 `insecure-context`（提示 HTTPS / localhost）；
 * 其余（无 navigator、`gpu` 为假值）一律 `no-navigator-gpu`。
 *
 * @param nav 形如 `{ gpu?, isSecureContext? }` 的对象；缺省 / `null` 视为无 navigator（node / SSR）。
 * @returns 是否支持及原因；不抛错。
 */
export function detectWebGPUSupport(
  nav?: { gpu?: unknown; isSecureContext?: boolean } | null,
): WebGPUSupportInfo {
  const hasGpu = !!(nav && nav.gpu);
  if (hasGpu) return { supported: true, reason: 'supported' };
  if (nav && nav.isSecureContext === false) return { supported: false, reason: 'insecure-context' };
  return { supported: false, reason: 'no-navigator-gpu' };
}

/** `WebGPUInitError.code` 的取值：初始化失败的五种可区分分支。 */
export type WebGPUInitErrorCode =
  | 'no-navigator-gpu'
  | 'insecure-context'
  | 'no-adapter'
  | 'no-canvas-context'
  | 'init-failed';

/**
 * 带稳定错误码的 WebGPU 初始化错误（`Context.initialize()` 失败时抛出）。
 *
 * 继承 `Error`：`message` 保留旧版英文消息串（兼容按消息判断的调用方），
 * 新代码按 `WebGPUInitError.code` 分派；`cause` 保存原始异常（`init-failed`），不静默吞错。
 */
export class WebGPUInitError extends Error {
  /** 失败分支：`no-navigator-gpu` / `insecure-context` / `no-adapter` / `no-canvas-context` / `init-failed`。 */
  readonly code: WebGPUInitErrorCode;
  /** 原始异常（`requestAdapter` / `requestDevice` 抛错时的那个 err），不静默吞错。 */
  readonly cause?: unknown;

  constructor(code: WebGPUInitErrorCode, message: string, cause?: unknown) {
    super(message);
    this.name = 'WebGPUInitError';
    this.code = code;
    this.cause = cause;
  }
}
