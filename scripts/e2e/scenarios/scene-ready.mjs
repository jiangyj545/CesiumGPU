/**
 * 场景 scene-ready — 起 vite + 无头 Chrome 打开离线示例页 public/examples/17_localImage.html
 * （DemoUtils.startup({ imagery:'none' })，影像层由页面自建：本地单图 /images/world.jpg 贴球，
 * 全部本地资源、不依赖外网，仍覆盖「影像层 settle」路径），
 * 等页面 harness 协议（demo-utils：__DEMO_OK / __ready / __errors / window.viewer），
 * 调 window.viewer.scene.whenReady({ timeoutMs: 15000 })，断言：
 *   ready === true、waitedMs < 10000、页面错误列表 __errors 为空。
 */
import fs from 'node:fs';
import path from 'node:path';
import { REPO, withPageSession, waitDemoPage, evaluate, sessionOutcome } from '../harness.mjs';

const PAGE = '/examples/17_localImage.html';
const READY_TIMEOUT_MS = 15000;
const MAX_WAITED_MS = 10000;
/** 页面初始只加载 SCENES[0]（/images/world.jpg）；gugong.jpg 是页面定义的第二场景资源，一并列入前置。 */
const LOCAL_IMAGES = ['public/images/world.jpg', 'public/data/images/gugong.jpg'];

export default {
  name: 'scene-ready',
  requires() {
    const missing = LOCAL_IMAGES.filter((p) => !fs.existsSync(path.join(REPO, p)));
    if (missing.length > 0) {
      return { ok: false, reason: `本地影像资源缺失（vite 从 public/ 直接 serve）：${missing.join(', ')}` };
    }
    return { ok: true, reason: '' };
  },
  async run(ctx) {
    const { result, error, cleanup } = await withPageSession(ctx, { name: 'scene-ready', pagePath: PAGE }, async (s) => {
      const page = await waitDemoPage(s.cdp);
      ctx.log(`[scene-ready] 页面启动：__ready=${page.ready} __DEMO_OK=${page.demoOk} hasViewer=${page.hasViewer} errors=${page.errors.length}`);
      const localImage = page.hasViewer
        ? await evaluate(s.cdp, `(async () => {
            const r = await fetch(${JSON.stringify('/images/world.jpg')});
            return { status: r.status, ok: r.ok };
          })()`).catch((e) => ({ status: 0, ok: false, error: String((e && e.message) || e) }))
        : { status: 0, ok: false, error: '页面没有 viewer（跳过 fetch 检查）' };
      const t0 = Date.now();
      const ready = page.hasViewer
        ? await evaluate(s.cdp, `(async () => window.viewer.scene.whenReady({ timeoutMs: ${READY_TIMEOUT_MS} }))()`)
        : null;
      const elapsedMs = Date.now() - t0;
      const after = await evaluate(s.cdp,
        '({ errors: Array.isArray(window.__errors) ? window.__errors.slice() : [] })'
      ).catch((e) => ({ errors: [`求值失败：${(e && e.message) || e}`] }));
      const checks = {
        pageReady: page.ready === true,
        demoOk: page.demoOk === true,
        hasViewer: page.hasViewer === true,
        localImageReachable: localImage.ok === true && localImage.status === 200,
        readyTrue: !!(ready && ready.ready === true),
        waitedUnder10s: !!(ready && typeof ready.waitedMs === 'number' && ready.waitedMs < MAX_WAITED_MS),
        pageErrorsEmpty: page.errors.length === 0,
        pageErrorsEmptyAfter: Array.isArray(after.errors) && after.errors.length === 0,
      };
      const failed = Object.keys(checks).filter((k) => checks[k] !== true);
      return {
        ok: failed.length === 0,
        error: failed.length === 0 ? null : `检查失败：${failed.join(', ')}`,
        details: {
          page: { demoOk: page.demoOk, ready: page.ready, hasViewer: page.hasViewer, errors: page.errors },
          localImage: { status: localImage.status, ok: localImage.ok === true, error: localImage.error || null },
          // imagery 快照保留在 ready 对象里（details.ready.imagery），便于判读 settle / missing / failed
          ready,
          elapsedMs,
          checks,
          pageErrorsAfter: after.errors,
          cdpErrors: s.cdpErrors,
        },
      };
    });
    return sessionOutcome(result, error, cleanup);
  },
};
