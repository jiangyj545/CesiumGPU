import { defineConfig } from 'vite';
import { wgslLoaderPlugin } from './vite.plugins';

/**
 * vite.lib.config.ts – P1-G 库构建：
 * entry = src/index.ts，ESM + UMD（global `CesiumGPU`），产物 dist-lib/。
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
 * configureSensorWorkerUrl 显式覆盖。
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
  plugins: [wgslLoaderPlugin()],
  build: {
    outDir: 'dist-lib',
    sourcemap: true,
    target: 'esnext',
    lib: {
      entry: 'src/index.ts',
      name: 'CesiumGPU',
      formats: ['es', 'umd'],
      fileName: (format) => `cesiumgpu.${format === 'es' ? 'es' : 'umd'}.js`,
    },
  },
});
