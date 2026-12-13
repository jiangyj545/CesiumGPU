import { defineConfig } from 'vite';
import { wgslLoaderPlugin } from './vite.plugins';

/**
 * vite.lib.config.ts – P1-G 库构建：
 * entry = src/index.ts，ESM + UMD（global `CesiumGPU`），产物 dist-lib/。
 * 与应用构建（vite.config.ts → dist/）互不影响；WGSL 内联走共享插件
 * （vite.plugins.ts）。pngjs 在 src 中无引用，不会进 bundle。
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
