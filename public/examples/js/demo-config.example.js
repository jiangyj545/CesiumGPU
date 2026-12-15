/**
 * 示例页可选配置模板（demo-config.example.js）
 * ============================================================
 * 用法：把本文件复制为同目录的 demo-config.js（与 demo-utils.js 同目录，
 * 即 public/examples/js/ 下），填入你自己的天地图 token。
 * demo-config.js 已被 .gitignore 忽略、不会入库；demo-utils.js 加载时会自动
 * 从同目录同步加载它，**不需要修改任何示例页**。
 *
 * 天地图 token 申请：https://console.tianditu.gov.cn/api/key
 *
 * 三种配置方式（优先级从高到低，命中即用；详见 docs/guides/quick-start.md）：
 *   1) URL 参数：示例页地址后追加 ?tdtToken=你的token（临时调试）
 *   2) 本文件：window.CESIUMGPU_DEMO_CONFIG = { tiandituToken: '你的token' }
 *   3) localStorage：浏览器控制台执行
 *        localStorage.setItem('cesiumgpu.tdtToken', '你的token')
 *
 * 三者都没有时示例不会中断：demo-utils.js 自动回退到不需要 token 的高德卫星底图，
 * 页面左下角显示可关闭提示条，控制台 console.warn 一次。
 */
window.CESIUMGPU_DEMO_CONFIG = {
  // 在这里填你的天地图浏览器端 token（不要把真实 token 提交进仓库）
  tiandituToken: '',
};
