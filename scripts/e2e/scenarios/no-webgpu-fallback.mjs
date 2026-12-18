/**
 * 场景 no-webgpu-fallback — 验证「无 WebGPU」链路（设计文档 §6 / T4）。
 *
 * 方法：withPageSession 先正常导航一次（页面真起一次 Viewer）；再在同一 target 上
 * Page.addScriptToEvaluateOnNewDocument 注入「删除 navigator.gpu」的脚本（把 gpu getter
 * 换成恒 undefined），二次 navTo 重新加载页面 → 注入先于页面脚本执行 →
 * detectWebGPUSupport 判 no-navigator-gpu → Viewer.initialize reject 为 WebGPUInitError，
 * 容器内出现 [data-gpu-error] 友好提示，页面把结果写 window.__SUPPORT / window.__CLEANUP，
 * 最后 destroy() 清理干净。
 *
 * 断言（含反例）：
 *  - __SUPPORT.hasGpu === false（反例自证：注入失效则 hasGpu 为 true，断言必红，防测试空转）；
 *  - supported / reason / errorName / errorCode / overlayText 全对上；
 *  - s.cdpErrors 为空（页面无未捕获异常）；
 *  - __CLEANUP.overlayGone === true（destroy 清理提示层）；
 *  - cleanupIsClean（Chrome / vite / profile 清理，由 sessionOutcome 结算）。
 */
import { withPageSession, evaluate, navTo, waitFor, sessionOutcome } from '../harness.mjs';

const PAGE = '/examples/webgpu-support.html';
const SUPPORT_TIMEOUT_MS = 60000;

export default {
  name: 'no-webgpu-fallback',
  requires() { return { ok: true, reason: 'Chrome 即可（无需真 WebGPU：注入删 navigator.gpu 后走降级分支）' }; },
  async run(ctx) {
    const { result, error, cleanup } = await withPageSession(ctx, {
      name: 'no-webgpu-fallback', pagePath: PAGE,
    }, async (s) => {
      // 首次导航已由 withPageSession 完成（真起一次 Viewer）；注入后二次加载走降级分支。
      // 同 URL 二次导航：navTo 以 location.href===url 判完成可能立即返回读到旧页面——用注入脚本
      // 置 window.__INJECTED 标记 + navTo 前清空旧 __SUPPORT/__CLEANUP，等两者同时满足才算新页就绪。
      await s.cdp.send('Page.addScriptToEvaluateOnNewDocument', {
        source: "window.__INJECTED = 1;Object.defineProperty(navigator,'gpu',{get:()=>undefined,configurable:true});",
      });
      await evaluate(s.cdp, 'window.__SUPPORT = undefined; window.__CLEANUP = undefined;');
      await navTo(s.cdp, s.pageUrl);
      await waitFor(s.cdp, SUPPORT_TIMEOUT_MS, 'window.__INJECTED === 1 && !!window.__SUPPORT',
        '注入页写 window.__SUPPORT（__INJECTED 标记已置位）');
      const support = await evaluate(s.cdp, 'window.__SUPPORT');
      const pageCleanup = await evaluate(s.cdp, 'window.__CLEANUP || null');
      const injected = await evaluate(s.cdp, 'window.__INJECTED === 1');
      ctx.log(`[no-webgpu-fallback] __SUPPORT=${JSON.stringify(support)} __CLEANUP=${JSON.stringify(pageCleanup)}`);

      const checks = {
        injectedMarker: injected === true,
        hasGpuFalse: support.hasGpu === false,
        supportedFalse: support.supported === false,
        reasonNoGpu: support.reason === 'no-navigator-gpu',
        errorNameWebGPUInitError: support.errorName === 'WebGPUInitError',
        errorCodeNoNavigatorGpu: support.errorCode === 'no-navigator-gpu',
        overlayTextMentionsWebGPU: typeof support.overlayText === 'string' && support.overlayText.includes('WebGPU'),
        overlayGone: !!(pageCleanup && pageCleanup.overlayGone === true),
        noCdpErrors: s.cdpErrors.length === 0,
      };
      const failed = Object.keys(checks).filter((k) => checks[k] !== true);
      return {
        ok: failed.length === 0,
        error: failed.length === 0 ? null : `检查失败：${failed.join(', ')}`,
        details: {
          pageUrl: s.pageUrl,
          support,
          pageCleanup,
          checks,
          cdpErrors: s.cdpErrors,
        },
      };
    });
    return sessionOutcome(result, error, cleanup);
  },
};
