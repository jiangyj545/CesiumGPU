/**
 * pbr-smoke — 打开离线 PBR 示例页 public/examples/138_pbrMaterials.html（DemoUtils.startup
 * ({ imagery:'none' })，程序化球阵 / 贴图 + 物理大气，全部本地资源、不依赖外网），
 * 等页面 harness 协议（demo-utils：__DEMO_OK / __ready / __errors / window.viewer）与
 * `window.__pbr.ready === true`，断言：
 *   __DEMO_OK === true、__pbr.ready === true、页面错误列表 __errors 为空、
 *   并用 `__pbr.probe(x, y)`（GPU 回读）取 3 个样件中心像素，数值进 details.probes。
 *
 * 只做冒烟（页面能跑、PBR 管线无校验错误、探针可回读）；数值判据（球心 vs Brdf.ts CPU
 * 参考、IBL 关灯对比、MASK 孔洞、doubleSided）由主会话真机验收脚本按设计 §7 做。
 */
import fs from 'node:fs';
import path from 'node:path';
import { REPO, withPageSession, waitDemoPage, evaluate, waitFor, sessionOutcome } from '../harness.mjs';

const PAGE = '/examples/138_pbrMaterials.html';
const PBR_READY_TIMEOUT_MS = 30000;
/** 探针样件：全金属镜面球、粗糙介质球、自发光块（名字与页面 CENTERS 一致）。 */
const PROBE_SAMPLES = ['m1_r0.05', 'm0_r1', 'emissive'];

export default {
  name: 'pbr-smoke',
  requires() {
    if (!fs.existsSync(path.join(REPO, 'public', PAGE))) {
      return { ok: false, reason: `示例页缺失：public${PAGE}` };
    }
    return { ok: true, reason: '' };
  },
  async run(ctx) {
    const { result, error, cleanup } = await withPageSession(ctx, { name: 'pbr-smoke', pagePath: PAGE }, async (s) => {
      const page = await waitDemoPage(s.cdp);
      ctx.log(`[pbr-smoke] 页面启动：__ready=${page.ready} __DEMO_OK=${page.demoOk} hasViewer=${page.hasViewer} errors=${page.errors.length}`);

      // 等 PBR 场景构建 + 首帧提交（页面 __pbr.ready）
      const pbrReady = await waitFor(s.cdp, PBR_READY_TIMEOUT_MS,
        '!!(window.__pbr && window.__pbr.ready === true)',
        '__pbr.ready === true（PBR 场景构建 + 首帧）').then(() => true).catch(() => false);

      // 探针：3 个样件中心像素（await GPU 回读）
      const probes = pbrReady
        ? await evaluate(s.cdp, `(async () => {
            const p = window.__pbr;
            const out = {};
            for (const name of ${JSON.stringify(PROBE_SAMPLES)}) {
              try {
                const pt = p.point(name);
                out[name] = Object.assign({ ok: true }, await p.probe(pt.x, pt.y));
              } catch (e) {
                out[name] = { ok: false, error: String((e && e.message) || e) };
              }
            }
            return out;
          })()`).catch((e) => ({ __error: String((e && e.message) || e) }))
        : null;

      const after = await evaluate(s.cdp,
        '({ errors: Array.isArray(window.__errors) ? window.__errors.slice() : [] })'
      ).catch((e) => ({ errors: [`求值失败：${(e && e.message) || e}`] }));

      const probeList = probes && !probes.__error ? PROBE_SAMPLES.map((n) => probes[n]) : [];
      const probesNumeric = probeList.length === PROBE_SAMPLES.length
        && probeList.every((p) => p && p.ok === true
          && [p.r, p.g, p.b, p.a].every((v) => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 255));
      const checks = {
        pageReady: page.ready === true,
        demoOk: page.demoOk === true,
        hasViewer: page.hasViewer === true,
        pbrReady: pbrReady === true,
        probesNumeric,
        pageErrorsEmpty: page.errors.length === 0,
        pageErrorsEmptyAfter: Array.isArray(after.errors) && after.errors.length === 0,
      };
      const failed = Object.keys(checks).filter((k) => checks[k] !== true);
      return {
        ok: failed.length === 0,
        error: failed.length === 0 ? null : `检查失败：${failed.join(', ')}`,
        details: {
          page: { demoOk: page.demoOk, ready: page.ready, hasViewer: page.hasViewer, errors: page.errors },
          pbrReady,
          probes: probes || null,
          pageErrorsAfter: after.errors,
          cdpErrors: s.cdpErrors,
          checks,
        },
      };
    });
    return sessionOutcome(result, error, cleanup);
  },
};
