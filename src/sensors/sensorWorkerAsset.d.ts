/**
 * sensorWorkerAsset.d.ts —— 为 sensorWorkerPool.ts 的 Vite `import.meta.glob(..., { query: '?worker&url' })`
 * 使用引入 Vite 客户端类型（ImportMeta.glob 与 `*?worker&url` 模块声明）。
 * src 下首份 .d.ts，仅参与类型检查（tsconfig include ["src"] 会带上它）；不会进入 dist-lib/types 对外声明面。
 */
/// <reference types="vite/client" />
