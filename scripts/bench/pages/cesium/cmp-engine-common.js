/**
 * cmp-engine-common.js — CesiumGPU engine-side compare page logic.
 * Shares the `window.__bench` protocol with the CesiumJS reference pages
 * (bench-common.js). Engine is loaded dynamically from `?engineUrl=`
 * (vite /@fs/<repo>/src/index.ts) so this file stays repo-path agnostic.
 */
/* eslint-env browser */

export async function bootEngineBench(sceneKind) {
  const q = new URLSearchParams(location.search);
  // GPU 背压门控开关（ViewerOptions.gpuBackpressureGating）：?gating=0 关闭，其余 = 开启（与引擎缺省一致）。
  const GATING = q.get('gating') !== '0';
  const numParam = (name, dflt) => {
    const v = parseFloat(q.get(name));
    return Number.isFinite(v) ? v : dflt;
  };
  const WARMUP = Math.max(1, Math.floor(numParam('warmup', 240)));
  const FRAMES = Math.max(10, Math.floor(numParam('frames', 300)));
  const FIXTURE = q.get('fixture');
  const ENGINE_URL = q.get('engineUrl');
  const CAM = (function () {
    const parts = (q.get('cam') || '').split(',').map((s) => parseFloat(s));
    if (parts.length !== 5 || parts.some((n) => !Number.isFinite(n))) return null;
    return { lon: parts[0], lat: parts[1], height: parts[2], headingDeg: parts[3], pitchDeg: parts[4] };
  })();

  window.__errors = [];
  addEventListener('error', (e) => window.__errors.push(String((e && (e.message || e.error)) || 'error')));
  addEventListener('unhandledrejection', (e) => {
    const r = e && e.reason;
    window.__errors.push(String((r && (r.stack || r.message)) || r || 'unhandledrejection'));
  });
  window.__benchStart = window.__benchStart || performance.now();

  let resolveReady = null;
  let rejectReady = null;
  const readyPromise = new Promise((resolve, reject) => {
    resolveReady = resolve;
    rejectReady = reject;
  });
  let sampling = false;
  const cpuSamples = [];
  let renderedTotal = 0; // 真渲染帧计数（Scene.render 调用次数；GPU 背压门控下 rAF 帧 ≠ 渲染帧，预热与采样窗都按它计）

  const bench = {
    gpuSupported: false,
    timingSource: 'raf',
    ready: readyPromise,
    sample: sample,
    done: false,
  };
  window.__bench = bench;
  setTimeout(() => {
    if (!bench.done) {
      const dbg = window.__benchDebug || null;
      const err = new Error('bench: ready timeout (120s) lastStats=' + JSON.stringify(dbg && dbg.lastStats) + ' errors=' + JSON.stringify(dbg && dbg.errors));
      window.__errors.push(err.message);
      rejectReady(err);
    }
  }, 120000);

  let viewer = null;
  let scene = null;
  let tileset = null;
  /** ready 前的 stats 时间线（约每 2 s 一条，最多 90 条；供编排端轮询诊断）。 */
  const dbgHist = [];

  boot().catch((e) => {
    window.__errors.push('bench: init failed: ' + String((e && e.stack) || e));
    rejectReady(new Error('init failed: ' + String((e && e.message) || e)));
  });

  async function boot() {
    if (!CAM || !FIXTURE || !ENGINE_URL) throw new Error('missing cam/fixture/engineUrl query params');
    const engine = await import(ENGINE_URL);
    viewer = new engine.Viewer('cesiumContainer', { autoQuality: false, requestRenderMode: false, gpuTiming: true, gpuBackpressureGating: GATING });
    // 与 CesiumJS 参照页对齐的「两侧共同设定」：引擎缺省没有天空盒/大气/雾/太阳/月亮 pass。
    // 椭球面必须无光照并置黑（引擎 Globe 缺省 enableLighting=true + 蓝色 baseColor，否则探针
    // 均值是受光蓝椭球）；必须在 initialize() 之前赋值：Globe.initialize() 创建椭球图元时
    // 捕获当时的 baseColor。背景色同样置黑（引擎缺省即黑，显式写出便于核对）。
    viewer.scene.globe.enableLighting = false;
    viewer.scene.globe.baseColor = new engine.Color(0, 0, 0, 1);
    viewer.scene.backgroundColor = new engine.Color(0, 0, 0, 1);
    await viewer.initialize();
    scene = viewer.scene;
    // 后处理（FXAA/bloom/godRays）、阴影、TAA 引擎缺省均关；显式写死，避免缺省变化时静默漂移。
    scene.postProcess.enabled = false;
    scene.shadow.enabled = false;
    scene.taa.enabled = false;
    const canvas = viewer.canvas;

    const device = viewer.context && viewer.context.device;
    if (device && device.addEventListener) {
      device.addEventListener('uncapturederror', (ev) => {
        const msg = (ev && ev.error && ev.error.message) || String(ev);
        window.__errors.push('GPU uncaptured error: ' + msg);
      });
    }

    viewer.camera.setView({
      destination: engine.Cartesian3.fromDegrees(CAM.lon, CAM.lat, CAM.height),
      orientation: {
        heading: (CAM.headingDeg * Math.PI) / 180,
        pitch: (CAM.pitchDeg * Math.PI) / 180,
        roll: 0,
      },
    });

    // CPU timing: wrap Scene.render() synchronous duration (same definition as design T2 cpuMs).
    const origRender = scene.render.bind(scene);
    scene.render = function wrappedRender() {
      const t0 = performance.now();
      const r = origRender.apply(scene, arguments);
      renderedTotal++;
      if (sampling) cpuSamples.push(performance.now() - t0);
      return r;
    };

    // cacheCapacity：对比夹具 city-b3dm 全量工作集 = 80×l1 + 80×l0 祖先 ≈ 160 条 content
    // （CesiumJS 默认 tile 缓存可全部驻留）。引擎缺省 64 会把工作集顶出 LRU → 每帧重发请求、
    // requested 永不归零（ready 判据卡死），因此放宽到足以容纳整个对比工作集。
    const tsOpts = { url: FIXTURE, scene: scene, maximumSseError: 16, cacheCapacity: 1024 };
    if (sceneKind === 'points') {
      tsOpts.pointSizePx = 2;
      tsOpts.pointAttenuation = false;
    }
    tileset = new engine.Tileset3D(tsOpts);
    await tileset.ready();

    bench.gpuSupported = scene.gpuTimingSupported === true;
    bench.timingSource = 'raf';

    let readyDone = false;
    let stableFrames = 0;
    viewer.preRender = () => {
      tileset.update(viewer.camera, viewer.canvas.height);
      const s = tileset.stats;
      if (!readyDone) {
        const now = performance.now();
        if (dbgHist.length === 0 || now - dbgHist[dbgHist.length - 1].t >= 2000) {
          dbgHist.push({ t: Math.round(now), selected: s.selected, requested: s.requested, cached: s.cached, failed: s.failed, drawn: s.drawn });
          if (dbgHist.length > 90) dbgHist.shift();
        }
      }
      window.__benchDebug = {
        lastStats: { selected: s.selected, requested: s.requested, cached: s.cached, failed: s.failed, drawn: s.drawn },
        history: dbgHist,
        errors: window.__errors.slice(),
      };
      if (readyDone) return;
      if (s.drawn > 0 && s.requested === 0 && s.failed === 0) stableFrames++;
      else stableFrames = 0;
      if (stableFrames >= 10) {
        readyDone = true;
        bench.done = true;
        resolveReady({
          loadMs: performance.now() - window.__benchStart,
          readyInfo: {
            criterion: 'drawn>0 && requested==0 && failed==0 for 10 consecutive frames',
            stats: { selected: s.selected, requested: s.requested, cached: s.cached, failed: s.failed, drawn: s.drawn },
          },
        });
      }
    };
  }

  function rafDelay(n) {
    return new Promise((resolve) => {
      let left = n;
      requestAnimationFrame(function tick() {
        if (--left <= 0) resolve();
        else requestAnimationFrame(tick);
      });
    });
  }


  // 门控下 rAF 帧 ≠ 渲染帧：等到「真渲染帧」达到 target 再放行（兜底 maxMs，正常路径不会触到）。
  function waitForRenders(target, maxMs) {
    return new Promise((resolve) => {
      const start = renderedTotal;
      const t0 = performance.now();
      requestAnimationFrame(function tick() {
        if (renderedTotal - start >= target || performance.now() - t0 >= maxMs) resolve(renderedTotal - start >= target);
        else requestAnimationFrame(tick);
      });
    });
  }
  // 记录每个 rAF 间隔进 out，直到窗口内真渲染帧达到 target（或撞到 maxRafFrames / maxMs 兜底）。
  function rafIntervalsUntilRenders(target, out, maxRafFrames, maxMs) {
    return new Promise((resolve) => {
      const start = renderedTotal;
      let prevTs = null;
      let rafs = 0;
      const t0 = performance.now();
      requestAnimationFrame(function tick(ts) {
        if (prevTs !== null) out.push(ts - prevTs);
        prevTs = ts;
        rafs++;
        if (renderedTotal - start >= target || rafs >= maxRafFrames || performance.now() - t0 >= maxMs) {
          resolve({ rafs, timeout: rafs >= maxRafFrames || performance.now() - t0 >= maxMs });
          return;
        }
        requestAnimationFrame(tick);
      });
    });
  }
  async function sample() {
    await rafDelay(WARMUP);
    // 门控下 WARMUP 个 rAF 可能只含少量 Scene.render（冷 JIT 会污染窗口）：再等到至少 max(60, WARMUP/4) 次真渲染（兜底 30 s）
    const warmOk = await waitForRenders(Math.max(60, Math.floor(WARMUP / 4)), 30000); // false = 撞到 30 s 兜底（异常信号）
    const frameMs = [];
    const gpuStart = scene.gpuTimingSupported === true && Array.isArray(scene.gpuFrameSamples) ? scene.gpuFrameSamples.length : -1;
    sampling = true;
    // 采样窗 = FRAMES 次真渲染帧（GPU 背压门控跳过的 rAF 不调 Scene.render；rAF 间隔照记进 frameMs）；兜底 200000 rAF / 60 s
    const win = await rafIntervalsUntilRenders(FRAMES, frameMs, 200000, 60000);
    sampling = false;
    // L17：探针帧不属于采样区间——GPU 样本在 runProbe() 之前切片（探针的 copyTextureToBuffer
    // 会额外产生 GPU 帧/样本）；先让出事件循环片刻，等在途的 mapAsync 回读回调把样本推入。
    await new Promise((resolve) => setTimeout(resolve, 25));
    let gpuMs = null;
    if (gpuStart >= 0 && Array.isArray(scene.gpuFrameSamples) && scene.gpuFrameSamples.length > gpuStart) {
      gpuMs = [];
      for (const s of scene.gpuFrameSamples.slice(gpuStart)) {
        if (s && typeof s.gpuMs === 'number' && Number.isFinite(s.gpuMs)) gpuMs.push(s.gpuMs);
      }
    }
    const probe = await runProbe();
    return {
      frameMs: frameMs,
      samplingWindow: { targetRenderedFrames: FRAMES, renderedFrames: cpuSamples.length, rafFrames: win.rafs, capped: win.timeout, warmupCapped: !warmOk },
      cpuMs: cpuSamples.slice(),
      cpuSource: 'scene.render-wrap',
      gpuMs: gpuMs,
      gpuSource: gpuMs && gpuMs.length > 0 ? 'timestamp-query' : null,
      workload: collectWorkload(),
      probes: probe,
      state: collectState(),
      pageErrors: window.__errors.slice(),
    };
  }

  // Center 64x64 GPU readback via frameHook copyTextureToBuffer (138_pbrMaterials pattern).
  async function runProbe() {
    const context = viewer.context;
    const device = context && context.device;
    const format = context && context.preferredFormat;
    const canvas = viewer.canvas;
    const gpuCanvas = canvas.getContext('webgpu');
    if (!device || !gpuCanvas || !format) return { error: 'no webgpu device/canvas/format' };
    const W = 64;
    const H = 64;
    const bytesPerRow = 256;
    const x = Math.max(0, Math.floor((canvas.width - W) / 2));
    const y = Math.max(0, Math.floor((canvas.height - H) / 2));
    let buf = null;
    try {
      gpuCanvas.configure({
        device: device,
        format: format,
        alphaMode: 'opaque',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
      });
      buf = device.createBuffer({ size: bytesPerRow * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      let copied = false;
      const doCopy = (encoder) => {
        if (copied) return;
        copied = true;
        encoder.copyTextureToBuffer(
          { texture: gpuCanvas.getCurrentTexture(), origin: { x: x, y: y } },
          { buffer: buf, bytesPerRow: bytesPerRow, rowsPerImage: H },
          [W, H, 1],
        );
      };
      scene.frameHooks.push(doCopy);
      const t0 = performance.now();
      while (!copied && performance.now() - t0 < 10000) {
        await new Promise((resolve) => requestAnimationFrame(resolve));
      }
      const idx = scene.frameHooks.indexOf(doCopy);
      if (idx !== -1) scene.frameHooks.splice(idx, 1);
      if (!copied) { buf.destroy(); return { error: 'probe: frameHook not executed within 10s' }; }
      await device.queue.onSubmittedWorkDone();
      await buf.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(buf.getMappedRange());
      const bgra = format === 'bgra8unorm' || format === 'bgra8unorm-srgb';
      const rgba = new Uint8Array(W * H * 4);
      for (let i = 0; i < W * H; i++) {
        const o = i * 4;
        rgba[o] = bgra ? src[o + 2] : src[o];
        rgba[o + 1] = src[o + 1];
        rgba[o + 2] = bgra ? src[o] : src[o + 2];
        rgba[o + 3] = 255;
      }
      buf.unmap();
      buf.destroy();
      return analyzePixels(rgba, W, H, { x: x, y: y, w: W, h: H, source: 'webgpu-copyTextureToBuffer' });
    } catch (e) {
      try { if (buf) buf.destroy(); } catch { /* cleanup only */ }
      return { error: String((e && e.message) || e) };
    }
  }

  // Same formula as bench-common.js analyzePixels.
  function analyzePixels(buf, W, H, region) {
    const bgR = buf[0];
    const bgG = buf[1];
    const bgB = buf[2];
    let nonBg = 0;
    let sumL = 0;
    let sumL2 = 0;
    let sr = 0;
    let sg = 0;
    let sb = 0;
    const n = W * H;
    for (let i = 0; i < n; i++) {
      const r = buf[i * 4];
      const g = buf[i * 4 + 1];
      const b = buf[i * 4 + 2];
      if (Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB) > 30) nonBg++;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      sumL += lum;
      sumL2 += lum * lum;
      sr += r;
      sg += g;
      sb += b;
    }
    const meanL = sumL / n;
    return {
      region: region,
      nonBgRatio: nonBg / n,
      variance: sumL2 / n - meanL * meanL,
      means: [sr / n, sg / n, sb / n],
      bg: [bgR, bgG, bgB],
    };
  }

  function collectWorkload() {
    const s = tileset ? tileset.stats : null;
    const stats = s ? { selected: s.selected, requested: s.requested, cached: s.cached, failed: s.failed, drawn: s.drawn } : null;
    let points = null;
    let batches = null;
    const pc = scene && scene.pointClouds;
    if (pc && pc.list) {
      batches = pc.size;
      let sum = 0;
      for (const b of pc.list) {
        if (typeof b.pointCount === 'number') sum += b.pointCount;
      }
      points = sum;
    }
    return {
      scene: sceneKind,
      tilesetStats: stats,
      drawnTiles: s ? s.drawn : null,
      selectedTiles: s ? s.selected : null,
      triangles: null,
      points: points,
      batches: batches,
    };
  }

  function collectState() {
    const diag = viewer ? viewer.getDiagnostics() : null;
    const g = scene && scene.globe ? scene.globe : null;
    const pp = scene && scene.postProcess ? scene.postProcess : null;
    const bc = g && g.baseColor ? g.baseColor : null;
    return {
      width: window.innerWidth,
      height: window.innerHeight,
      canvasWidth: (viewer && viewer.canvas ? viewer.canvas : scene.canvas).width,
      canvasHeight: (viewer && viewer.canvas ? viewer.canvas : scene.canvas).height,
      dpr: window.devicePixelRatio,
      renderScale: diag ? diag.viewer.renderScale : null,
      requestRenderMode: diag ? diag.viewer.requestRenderMode : null,
      // GPU 背压门控留痕：是否生效 / 被门控跳过的 rAF 帧数（0 = 门控未触发，数字与关闭门控同口径）
      gpuBackpressureGating: diag ? diag.viewer.gpuBackpressureGating : null,
      gpuGatedFrames: diag ? diag.viewer.gpuGatedFrames : null,
      gpuHeldFrames: diag ? diag.viewer.gpuHeldFrames : null,
      // Scene.getDiagnostics().scene.taa 的语义是「TaaController 已创建」而非「已启用」；
      // 这里直接读控制器 enabled，原诊断字段改名 taaControllerExists 保留以免再误读。
      taa: scene && scene.taa ? scene.taa.enabled === true : null,
      taaControllerExists: diag ? diag.scene.taa : null,
      shadows: scene && scene.shadow ? scene.shadow.enabled === true : null,
      postProcessEnabled: pp ? pp.enabled === true : null,
      postProcessStages: diag ? diag.scene.postProcessStages : null,
      // 后处理子项均以 PostProcessManager.enabled 为主开关（主开关 false 时整条后处理链不执行），
      // 这里报「主开关门控后的生效值」，避免 bloom 缺省参数 enabled=true 被误读为已开启。
      fxaa: pp ? pp.enabled === true && pp.fxaa.enabled === true : null,
      bloom: pp ? pp.enabled === true && pp.bloom.enabled === true : null,
      godRays: pp ? pp.enabled === true && pp.godRays.enabled === true : null,
      globeShow: g ? g.show === true : null,
      globeLighting: g ? g.enableLighting === true : null,
      globeBaseColor: bc ? [bc.red, bc.green, bc.blue, bc.alpha] : null,
      // 两侧均保留默认方向光照亮 3D Tiles 内容（引擎 Scene 缺省 DirectionalLight intensity=1.2）；
      // 只有地表椭球按 CesiumJS 参照页口径关闭光照并置黑。
      lights: scene && Array.isArray(scene.lights)
        ? scene.lights.map((l) => ({ intensity: l.intensity, ambientIntensity: l.ambientIntensity }))
        : null,
      // 引擎缺省没有这些 pass（与 CesiumJS 参照页的显式关闭对应）。
      skyBox: false,
      skyAtmosphere: false,
      fog: false,
      sun: false,
      moon: false,
      imageryLayers: diag ? diag.scene.imageryLayers : null,
      tilesets: diag ? diag.scene.tilesets : null,
      primitives: diag ? diag.scene.primitives : null,
      gpuTimingSupported: scene ? scene.gpuTimingSupported === true : null,
    };
  }

}
