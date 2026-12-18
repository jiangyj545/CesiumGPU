import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { wgslLoaderPlugin, examplesDirectoryIndexPlugin } from './vite.plugins';

export default defineConfig({
  root: '.',
  publicDir: 'public',
  resolve: {
    // scripts/bench/pages/*.html 用 `@engine` 别名导入引擎（bench 临时 vite 配置里也定义了同名
    // 别名）；根配置的依赖扫描会扫到这些页面，这里定义同一别名避免 "could not be resolved" 噪音。
    alias: {
      '@engine': fileURLToPath(new URL('./src/index.ts', import.meta.url)),
      '@engine-src': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
    target: 'esnext',
  },
  server: {
    port: 3000,
    open: true,
    // .omc/ 是 OMC 运行态目录（handoffs / tmp 夹具 / 真机验证用的 Chrome 用户数据目录），
    // 后者运行时每秒写上百个文件；vite 默认只忽略 node_modules/.git，不排除会把模块
    // 转换拖慢几十倍（2026-12-05 实测 /src/scene/Globe.ts 10 ms → 21–60 s）。
    watch: {
      ignored: ['**/.omc/**'],
    },
    fs: {
      // 场景引导页(public/scenes)经 /@fs 读平台仓(仿真)场景 JSON 透传 &spec=
      // —— 90 页城市锚点只在带 spec 时对准 SSE 航线(缺省会偏 ~270m 出视锥)
      allow: ['.', 'D:/work/仿真'],
    },
  },
  // Inline WGSL shader files as raw strings（插件实现在 vite.plugins.ts，
  // 与 vite.lib.config.ts 共享）
  assetsInclude: ['**/*.wgsl'],
  // draco3dgltf 的解码胶水是 CJS 文件：必须在 dev 启动时显式预打包成 ESM，
  // 否则冷缓存下首次页面加载会直接 /@fs 提供 CJS（Chrome 报 "does not provide
  // an export named 'default'"）。本项目入口是 public/examples 静态页，Vite 的
  // 启动扫描看不到它们，只能靠这里声明。
  optimizeDeps: {
    include: ['draco3dgltf/draco_decoder_gltf_nodejs.js'],
  },
  plugins: [examplesDirectoryIndexPlugin(), wgslLoaderPlugin()],
});
