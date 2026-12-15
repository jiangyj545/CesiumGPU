/**
 * 场景 diagnostics-zero-after-destroy — 在离线示例页 17_localImage.html 的同一个 window.viewer 上
 * （本地单图影像 /images/world.jpg，不依赖外网；实测初始挂 1 个影像层），
 * 先取 live 诊断（确认场景确实有内容），调 viewer.destroy()，再取 viewer.getDiagnostics()，断言：
 *   viewer.destroyed === true、scene.destroyed === true、initialized === false、
 *   场景侧全部计数字段为 0、primitives 为 0、taa/shadow 为 false、leaks 与 errors 为空。
 */
import fs from 'node:fs';
import path from 'node:path';
import { REPO, withPageSession, waitDemoPage, evaluate, sessionOutcome } from '../harness.mjs';

const PAGE = '/examples/17_localImage.html';
/** 页面初始只加载 SCENES[0]（/images/world.jpg）；gugong.jpg 是页面定义的第二场景资源，一并列入前置。 */
const LOCAL_IMAGES = ['public/images/world.jpg', 'public/data/images/gugong.jpg'];
const ZERO_FIELDS = ['renderPasses', 'entities', 'imageryLayers', 'tilesets', 'splats',
  'effects', 'localLights', 'postProcessStages', 'readinessWaiters'];

const PROBE = `(async () => {
  const out = { live: null, dead: null, destroyError: null, fatal: null };
  try {
    const viewer = window.viewer;
    out.live = viewer.getDiagnostics();
    try { viewer.destroy(); } catch (e) { out.destroyError = String((e && e.stack) || e); }
    out.dead = viewer.getDiagnostics();
  } catch (e) {
    out.fatal = String((e && e.stack) || e);
  }
  out.pageErrors = Array.isArray(window.__errors) ? window.__errors.slice() : [];
  return out;
})()`;

export default {
  name: 'diagnostics-zero-after-destroy',
  requires() {
    const missing = LOCAL_IMAGES.filter((p) => !fs.existsSync(path.join(REPO, p)));
    if (missing.length > 0) {
      return { ok: false, reason: `本地影像资源缺失（vite 从 public/ 直接 serve）：${missing.join(', ')}` };
    }
    return { ok: true, reason: '' };
  },
  async run(ctx) {
    const { result, error, cleanup } = await withPageSession(ctx, {
      name: 'diagnostics-zero-after-destroy', pagePath: PAGE,
    }, async (s) => {
      const page = await waitDemoPage(s.cdp);
      ctx.log(`[diagnostics-zero-after-destroy] 页面启动：__ready=${page.ready} __DEMO_OK=${page.demoOk} hasViewer=${page.hasViewer}`);
      const probe = page.hasViewer ? await evaluate(s.cdp, PROBE) : null;
      const live = probe ? probe.live : null;
      const dead = probe ? probe.dead : null;
      const deadScene = dead ? dead.scene : null;
      const nonZero = [];
      if (deadScene && typeof deadScene === 'object') {
        for (const f of ZERO_FIELDS) if (deadScene[f] !== 0) nonZero.push(`${f}=${deadScene[f]}`);
      }
      const checks = {
        hasViewer: page.hasViewer === true,
        liveAlive: !!(live && live.viewer && live.viewer.destroyed === false
          && live.scene && live.scene.initialized === true),
        liveHasContent: !!(live && live.scene && live.scene.renderPasses >= 6 && live.scene.imageryLayers > 0),
        destroyNoThrow: !!(probe && probe.destroyError === null),
        viewerDestroyed: !!(dead && dead.viewer && dead.viewer.destroyed === true),
        sceneDestroyed: !!(deadScene && deadScene.destroyed === true),
        sceneInitializedFalse: !!(deadScene && deadScene.initialized === false),
        numericFieldsZero: !!deadScene && nonZero.length === 0,
        primitivesZero: !!(deadScene && deadScene.primitives
          && deadScene.primitives.opaque === 0 && deadScene.primitives.transparent === 0),
        flagsFalse: !!(deadScene && deadScene.taa === false && deadScene.shadow === false),
        leaksEmpty: !!(deadScene && Array.isArray(deadScene.leaks) && deadScene.leaks.length === 0),
        errorsEmpty: !!(deadScene && Array.isArray(deadScene.errors) && deadScene.errors.length === 0),
      };
      const failed = Object.keys(checks).filter((k) => checks[k] !== true);
      return {
        ok: failed.length === 0,
        error: failed.length === 0 ? null : `检查失败：${failed.join(', ')}`,
        details: {
          checks,
          nonZeroFields: nonZero,
          live: live ? { viewer: live.viewer, scene: live.scene } : null,
          dead: dead ? { viewer: dead.viewer, scene: dead.scene } : null,
          destroyError: probe ? probe.destroyError : null,
          fatal: probe ? probe.fatal : null,
          pageErrors: probe ? probe.pageErrors : [],
          cdpErrors: s.cdpErrors,
        },
      };
    });
    return sessionOutcome(result, error, cleanup);
  },
};
