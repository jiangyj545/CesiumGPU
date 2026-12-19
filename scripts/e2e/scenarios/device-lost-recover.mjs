/**
 * device-lost-recover — 设备丢失与恢复闭环（真 WebGPU）。
 *
 * 注入：Page.addScriptToEvaluateOnNewDocument 包装 GPUAdapter.prototype.requestDevice，
 * 把返回设备的 lost 属性换成可控 Promise（首选 Object.defineProperty 实例遮蔽，失败兜底
 * Proxy），window.__simulateDeviceLoss() 解析它 → 走引擎真实 lost 事件路径。
 * 反例自证：window.__INJECTED === 1 必须为真（注入失效必红），details 带 injected。
 * 边界：真实驱动级崩溃无法用脚本触发；覆盖 lost 事件路径、设备重建、场景重挂。
 */
import fs from 'node:fs';
import path from 'node:path';
import { REPO, sleep, withPageSession, evaluate, navTo, waitFor, sessionOutcome } from '../harness.mjs';

const PAGE = '/examples/device-lost.html';
const NEED_FILES = ['public/examples/device-lost.html', 'public/images/world.jpg'];

const INJECTION = `(() => {
  if (window.__INJECTED === 1) return;
  window.__INJECTED = 1;
  window.__lostCount = 0;
  window.__injectionModes = [];
  function install(device) {
    var resolveLost = null;
    var controlled = new Promise(function (resolve) { resolveLost = resolve; });
    window.__lostCount += 1;
    window.__simulateDeviceLoss = function () {
      if (!resolveLost) return false;
      var r = resolveLost;
      resolveLost = null;
      r({ reason: 'unknown', message: 'simulated' });
      return true;
    };
    try {
      // 首选：实例上 defineProperty 遮蔽原型 lost getter（GPUDevice 平台对象可扩展时生效）
      Object.defineProperty(device, 'lost', { configurable: true, get: function () { return controlled; } });
      window.__injectionModes.push('defineProperty');
      return device;
    } catch (err) {
      // 兜底：不可扩展 / 不可配置时 Proxy 包装（get 拦截对 accessor 属性同样有效）
      window.__injectionModes.push('proxy:' + String((err && err.message) || err).slice(0, 80));
      return new Proxy(device, {
        get: function (target, prop) {
          if (prop === 'lost') return controlled;
          var v = Reflect.get(target, prop, target);
          return typeof v === 'function' ? v.bind(target) : v;
        },
      });
    }
  }
  var proto = (window.GPUAdapter && window.GPUAdapter.prototype) || null;
  if (proto && typeof proto.requestDevice === 'function') {
    var orig = proto.requestDevice;
    proto.requestDevice = function (descriptor) {
      var adapter = this;
      return orig.call(adapter, descriptor).then(function (device) { return install(device); });
    };
  } else {
    window.__injectionModes.push('no-GPUAdapter');
  }
})();`;

export default {
  name: 'device-lost-recover',
  requires() {
    const missing = NEED_FILES.filter((p) => !fs.existsSync(path.join(REPO, p)));
    if (missing.length > 0) return { ok: false, reason: `文件缺失：${missing.join(', ')}` };
    return { ok: true, reason: '需要真 WebGPU（headless Chrome --enable-unsafe-webgpu）；device.lost 由注入模拟' };
  },
  async run(ctx) {
    const { result, error, cleanup } = await withPageSession(ctx, { name: 'device-lost-recover', pagePath: PAGE }, async (s) => {
      // 首轮导航（无注入）先等页面自己就绪，排除「页面本来就红」
      await waitFor(s.cdp, 60000, 'window.__ready === true', '首轮页面就绪（注入前）');
      // 装注入 + 清页面协议标记 + 二次导航（addScriptToEvaluateOnNewDocument 只对后续文档生效）
      await s.cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: INJECTION });
      await evaluate(s.cdp, 'window.__INJECTED = 0; window.__ready = false; window.__frames = 0; window.__recovered = false; window.__report = null; window.__errors = [];');
      await navTo(s.cdp, s.pageUrl);
      await waitFor(s.cdp, 60000, 'window.__INJECTED === 1 && window.__ready === true && window.__frames > 0', '注入页就绪且帧计数增长');
      const injected = await evaluate(s.cdp, 'window.__INJECTED === 1');
      const injectionModes = await evaluate(s.cdp, 'Array.isArray(window.__injectionModes) ? window.__injectionModes : []');
      const initial = await evaluate(s.cdp, 'window.__state()');
      // ② 模拟设备丢失 → lost 事件 → 遮罩 + 停帧
      const simulated = await evaluate(s.cdp, 'window.__simulateDeviceLoss()');
      await waitFor(s.cdp, 10000, '(() => { const st = window.__state(); return st.deviceLost === true && st.hasOverlay === true; })()', 'deviceLost===true 且 [data-gpu-lost] 遮罩出现');
      const lostState = await evaluate(s.cdp, 'window.__state()');
      const f1 = lostState.frames;
      await sleep(800);
      const f2 = (await evaluate(s.cdp, 'window.__state()')).frames;

      // ③ 等页面自动 recover（onDeviceLost 延迟 2s 调 viewer.recover()）
      await waitFor(s.cdp, 40000, '(() => { const st = window.__state(); return st.recovered === true && st.hasOverlay === false && st.deviceLost === false; })()', '自动 recover 完成（__recovered / 遮罩移除 / deviceLost=false）');
      const recoveredState = await evaluate(s.cdp, 'window.__state()');
      // 帧数恢复增长（f3 > f2）
      let f3 = recoveredState.frames;
      const tFrame = Date.now();
      while (!(f3 > f2) && Date.now() - tFrame < 10000) {
        await sleep(100);
        f3 = (await evaluate(s.cdp, 'window.__state()')).frames;
      }
      const lostCount = await evaluate(s.cdp, 'window.__lostCount');
      const remount = await evaluate(s.cdp, 'window.__remount');
      // ⑤ 画布非全黑：GPU 回读 3 像素，轮询等重挂的影像瓦片到位（最长 15s）
      let probe = null;
      let notBlack = false;
      const tProbe = Date.now();
      while (Date.now() - tProbe < 15000) {
        try { probe = await evaluate(s.cdp, 'window.__probePixels()'); }
        catch (e) { probe = { error: String((e && e.message) || e) }; }
        const px = probe && Array.isArray(probe.pixels) ? probe.pixels : [];
        if (px.some((p) => p.r + p.g + p.b >= 60)) { notBlack = true; break; }
        await sleep(500);
      }
      // ⑥ 恢复后的场景内容：影像层可渲染、实体可见（页面状态字段；影像瓦片重拉后 renderLayer 仍在）
      let afterState = recoveredState;
      const tLayers = Date.now();
      while (Date.now() - tLayers < 10000) {
        afterState = await evaluate(s.cdp, 'window.__state()');
        if (afterState.imageryRenderable === true && afterState.entityVisible === true) break;
        await sleep(250);
      }
      const pageErrors = await evaluate(s.cdp, 'Array.isArray(window.__errors) ? window.__errors.slice() : []');
      const cdpErrors = s.cdpErrors.slice();
      const report = recoveredState.report || {};
      const recoveredList = Array.isArray(report.recovered) ? report.recovered : [];
      const needsList = Array.isArray(report.needsRemount) ? report.needsRemount : [];
      const includesAll = (list, keys) => keys.every((k) => list.includes(k));
      const checks = {
        injected: injected === true,
        initialNotLost: initial.deviceLost === false,
        simulated: simulated === true,
        lostObserved: lostState.deviceLost === true && lostState.hasOverlay === true,
        framesStopped: f2 === f1,
        recoveredFlag: recoveredState.recovered === true,
        overlayGone: recoveredState.hasOverlay === false,
        deviceLostFalse: recoveredState.deviceLost === false,
        framesResumed: f3 > f2,
        reportRecoveredNonEmpty: recoveredList.length > 0,
        lostCountAtLeast2: typeof lostCount === 'number' && lostCount >= 2,
        canvasNotBlack: notBlack,
        pageErrorsEmpty: Array.isArray(pageErrors) && pageErrors.length === 0,
        noCdpErrors: cdpErrors.length === 0,
        // 场景内容（丢失前已挂）：影像层 / 实体 / 页面自挂 primitive / shadow caster 各 ≥ 1
        initialContentMounted:
          initial.imageryLayers >= 1 && initial.entities >= 1 && initial.primitiveCount >= 1 && initial.shadowCasters >= 1,
        reportRecoveredBase: includesAll(recoveredList, ['camera', 'lights', 'globe']),
        reportRecoveredImagery: recoveredList.includes('imagery'),
        reportRecoveredEntities: recoveredList.includes('entities'),
        reportNeedsPrimitives: needsList.includes('primitives'),
        reportNeedsShadowCasters: needsList.includes('shadowCasters'),
        // 自动恢复：影像层列表长度不变且可渲染；实体仍在且可见
        imageryLayersPreserved: afterState.imageryLayers === initial.imageryLayers && afterState.imageryLayers > 0,
        imageryRenderable: afterState.imageryRenderable === true,
        entitiesPreserved: afterState.entities === initial.entities && afterState.entityVisible === true,
        // 页面重挂：primitive 数与 caster 数恢复到丢失前
        primitiveRemounted: remount.primitive === true && afterState.primitiveCount >= initial.primitiveCount,
        shadowCasterRemounted: remount.shadowCaster === true && afterState.shadowCasters >= initial.shadowCasters,
      };
      const failed = Object.keys(checks).filter((k) => checks[k] !== true);
      const details = {
        injected,
        injectionModes,
        initial,
        f1, f2, f3,
        lostCount,
        remount,
        lostInfo: await evaluate(s.cdp, 'window.__lostInfo'),
        report: recoveredState.report,
        afterState,
        probe,
        pageErrors: pageErrors.slice(0, 5),
        cdpErrors: cdpErrors.slice(0, 5),
        checks,
        failedChecks: failed,
      };
      return { ok: failed.length === 0, error: failed.length === 0 ? null : `检查未过：${failed.join(', ')}`, details };
    });
    return sessionOutcome(result, error, cleanup);
  },
};
