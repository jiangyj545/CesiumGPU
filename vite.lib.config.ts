import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { basename } from 'node:path';
import { defineConfig, type Plugin } from 'vite';
import { wgslLoaderPlugin } from './vite.plugins';

/**
 * 库构建把 `*.wasm?url` 发射为独立资产 `dist-lib/assets/<name>-<hash>.wasm`，并返回
 * 相对字面量 `'./assets/<name>-<hash>.wasm'`（运行时由 `src/loader/libAssetUrl.ts` 以
 * 库文件所在目录为基准解析，与 worker URL 同一口径）。
 *
 * 为什么不用 Vite 默认：Vite 5 的 lib 模式把 asset 一律内联成 base64
 * （`shouldInline`: `if (config.build.lib) return true`），184 KB 的 Draco wasm 会变成
 * ~245 KB base64 塞进 ESM / UMD 两份产物，且不走 `renderBuiltUrl`；这里在 `vite:asset`
 * 之前接管 `.wasm?url`，产出的相对路径与 worker 资源一致，子路径部署安全。
 */
function wasmLibAssetPlugin(): Plugin {
  return {
    name: 'cesiumgpu-wasm-lib-asset',
    apply: 'build',
    enforce: 'pre',
    async load(id) {
      const match = /^(.+\.wasm)\?url$/.exec(id);
      if (!match) return null;
      const file = match[1];
      const source = await readFile(file);
      const hash = createHash('sha256').update(source).digest('hex').slice(0, 8);
      const fileName = `assets/${basename(file, '.wasm')}-${hash}.wasm`;
      this.emitFile({ type: 'asset', fileName, source });
      return `export default ${JSON.stringify(`./${fileName}`)};`;
    },
  };
}

/**
 * vite.lib.config.ts – P1-G 库构建：
 * entry = src/index.ts，ESM（`cesiumgpu.es.mjs`，Node 原生 ESM import）+ UMD（`cesiumgpu.umd.js`，
 * global `CesiumGPU`），产物 dist-lib/。
 * 与应用构建（vite.config.ts → dist/）互不影响；WGSL 内联走共享插件
 * （vite.plugins.ts）。pngjs 在 src 中无引用，不会进 bundle。
 *
 * 子路径部署（P-A2）：库产物里的 Worker 资源地址不能是站点根绝对路径
 * `/assets/...`（部署到 https://host/<子路径>/ 会 404）。这里 base 固定 './'，
 * 并用 experimental.renderBuiltUrl 把 JS 产物里引用的资源地址写成相对路径
 * 「字符串字面量」（如 './assets/sensorEncode.worker-*.js'）——不用 Vite 默认的
 * base:'./' 运行时表达式（import.meta.url / currentScript||baseURI，无法二次解析、
 * 且在 UMD 空沙箱顶层求值会抛 require ReferenceError）；运行时由
 * src/sensors/workerUrl.ts 以「库文件所在目录」为基准解析，也可用
 * configureSensorWorkerUrl 显式覆盖。WASM 资产（Draco 解码器）同样以相对字面量
 * `./assets/draco_decoder_gltf-*.wasm` 进产物，由 src/loader/libAssetUrl.ts 解析，
 * 可用 configureDracoDecoder({ wasmUrl | wasmBinary }) 覆盖（见 wasmLibAssetPlugin）。
 *
 * ```bash
 * npm run build:lib        # 产物 + 类型声明（dist-lib/）
 * ```
 */
export default defineConfig({
  // 库构建不拷贝 public/：那是示例页与演示数据（331 MB / 2352 文件），
  // 库产物没有任何代码读它们；不关掉会把整棵 public/ 塞进 dist-lib/。
  // 开发服务器走 vite.config.ts，public/ 行为不变。
  publicDir: false,
  base: './',
  experimental: {
    renderBuiltUrl(filename, { type, hostType }) {
      // 只对「JS 产物引用的资源」返回相对字面量；CSS/HTML（本库没有）等走默认。
      // 返回 undefined 会退回 base:'./' 的默认机制，那正是要绕开的运行时表达式。
      if (type === 'asset' && hostType === 'js') return `./${filename}`;
      return undefined;
    },
  },
  plugins: [wasmLibAssetPlugin(), wgslLoaderPlugin()],
  // Draco 解码胶水在 Node 分支有 `__dirname + "/"`（仅用于默认 locateFile 路径，我们总是
  // 传 wasmBinary，不会用到）；ESM 产物在 Node 里加载时裸 `__dirname` 会 ReferenceError。
  // 替换成 "." 让 ESM 产物在 Node/SSR 消费者下也能完成 Draco 初始化（浏览器分支不碰它）。
  define: { __dirname: JSON.stringify('.') },
  build: {
    outDir: 'dist-lib',
    sourcemap: true,
    target: 'esnext',
    lib: {
      entry: 'src/index.ts',
      name: 'CesiumGPU',
      formats: ['es', 'umd'],
      // ESM 产物用 `.mjs`：仓库 package.json 没有 `"type": "module"`，`.js` 会被 Node 按 CJS
      // 解析（旧版 Node 连 `import()` 都失败）；`.mjs` 解锁 Node ≥20 原生 import，
      // 同时不改动仓库内 `.js` 文件与 UMD 经典脚本的解析语义。UMD 保持 `.js`。
      fileName: (format) => `cesiumgpu.${format === 'es' ? 'es.mjs' : 'umd.js'}`,
    },
  },
});
